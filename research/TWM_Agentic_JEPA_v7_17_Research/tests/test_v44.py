"""v4.4 checks: weight updates are real; predictions cannot mutate any world."""
import inspect,unittest
import numpy as np
import torch
from itertools import product
from twm_v44.repair import EpisodicNeuralRepair, FitConfig,PolynomialNeuralHead
from twm_v44.active import AdaptiveResearcher


class ConstantPredictor(torch.nn.Module):
    def forward(self,X,y,mask,q,n):
        z=torch.zeros((len(q),),dtype=q.dtype)
        return z,z,z


class RepairTests(unittest.TestCase):
    def setUp(self):
        self.x=np.asarray(list(product((-1,1),repeat=3))[:5],dtype=np.float32)
        self.y=np.asarray([-1,1,1,-1,-1],dtype=np.float32)
        self.config=FitConfig(steps=100)

    def test_neural_weights_are_fitted(self):
        a=EpisodicNeuralRepair(self.x,self.y,self.config)
        self.assertEqual(a.fit_events,1)
        self.assertTrue(np.any(np.abs(a.model.weight.detach().numpy())>1e-4))

    def test_measurement_updates_parameters(self):
        a=EpisodicNeuralRepair(self.x,self.y,self.config)
        w=a.model.weight.detach().numpy().copy()
        q=np.asarray([1,-1,1],dtype=np.float32)
        a.observe(q,+1)
        self.assertGreater(np.linalg.norm(w-a.model.weight.detach().numpy()),.001)
        self.assertEqual(a.fit_events,2)
        self.assertEqual(len(a.y),6)

    def test_proposals_do_not_train_or_write_world(self):
        a=EpisodicNeuralRepair(self.x,self.y,self.config)
        w=a.model.weight.detach().clone()
        proposal=a.propose([[1,-1,1]])
        self.assertFalse(proposal.may_update_world)
        self.assertEqual(proposal.status,'provisional_neural_repair')
        self.assertEqual(a.fit_events,1)
        self.assertTrue(torch.equal(w,a.model.weight))

    def test_saved_neural_state_restores_same_predictions(self):
        import tempfile
        from pathlib import Path
        a=EpisodicNeuralRepair(self.x,self.y,self.config)
        q=np.asarray([[1,-1,1]],np.float32)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'world_adapter.npz'
            a.save_state(path)
            b=EpisodicNeuralRepair.load_state(path)
            np.testing.assert_allclose(a.probabilities(q),b.probabilities(q),atol=1e-6)
            self.assertEqual(len(a.y),len(b.y))

    def test_input_validation(self):
        with self.assertRaises(ValueError):EpisodicNeuralRepair(self.x,self.y[:-1])
        with self.assertRaises(ValueError):EpisodicNeuralRepair(np.concatenate([self.x,self.x]),np.concatenate([self.y,self.y]))
        with self.assertRaises(ValueError):EpisodicNeuralRepair(self.x,np.zeros_like(self.y))

    def test_cannot_fabricate_external_measurement(self):
        a=EpisodicNeuralRepair(self.x,self.y,self.config)
        with self.assertRaises(ValueError):a.observe([1,-1,1],0)
        self.assertEqual(a.fit_events,1)

    def test_observed_rows_are_order_invariant(self):
        a=EpisodicNeuralRepair(self.x,self.y,self.config)
        inds=[3,1,4,0,2]
        b=EpisodicNeuralRepair(self.x[inds],self.y[inds],self.config)
        q=np.asarray([[1,-1,1],[-1,1,1]],dtype=np.float32)
        np.testing.assert_allclose(a.probabilities(q),b.probabilities(q),atol=1e-5)

    def test_factor_permutation_invariant(self):
        q=np.asarray([[1,-1,1]],dtype=np.float32)
        a=EpisodicNeuralRepair(self.x,self.y,self.config)
        inds=[2,0,1]
        b=EpisodicNeuralRepair(self.x[:,inds],self.y,self.config)
        np.testing.assert_allclose(a.probabilities(q),b.probabilities(q[:,inds]),atol=1e-5)

    def test_no_future_rule_in_runtime_code(self):
        import twm_v44.repair as rep
        import twm_v44.active as active
        code=inspect.getsource(rep)+inspect.getsource(active)
        for forbidden in ('make_law(', 'twm.oracle','twm_v43.benchmark', 'true_law'):
            self.assertNotIn(forbidden,code)

    def test_active_probe_requires_observation(self):
        res=AdaptiveResearcher(ConstantPredictor(),self.x,self.y,fit_config=self.config)
        proposed=res.choose('random')
        with self.assertRaises(RuntimeError):res.choose('random')
        self.assertEqual(res.adapter.fit_events,1)
        info=res.observe(proposed,+1)
        self.assertEqual(info['neural_update']['fit_events'],2)
        self.assertFalse(info['may_update_world'])

    def test_neural_provisional_only(self):
        res=AdaptiveResearcher(ConstantPredictor(),self.x,self.y,fit_config=self.config)
        new=res.provisional([1,-1,1])
        self.assertEqual(new['status'],'provisional_repaired_hypothesis')
        self.assertTrue(new['requires_independent_validation'])
        self.assertFalse(new['may_update_world'])
        old=res.provisional(self.x[0])
        self.assertEqual(old['status'],'measured_event')

    def test_bad_probe_cannot_update_adapter(self):
        res=AdaptiveResearcher(ConstantPredictor(),self.x,self.y,fit_config=self.config)
        p=res.choose('random')
        with self.assertRaises(ValueError):res.observe(object(),1)
        self.assertEqual(res.adapter.fit_events,1)
        self.assertEqual(res.planner._proposed,p)

    def test_holdout_preserved_separate_in_benchmark(self):
        from twm_v44 import benchmark
        s=inspect.getsource(benchmark)
        self.assertIn('perm[observed:observed+reserved]',s)
        self.assertIn('perm[observed+reserved:]',s)
        self.assertIn("'reserved_never_probed'",s)

    def test_8_factors_supported(self):
        allx=np.asarray(list(product((-1,1),repeat=8))[:10],dtype=np.float32)
        y=np.asarray([-1,1]*5,dtype=np.float32)
        a=EpisodicNeuralRepair(allx,y,FitConfig(steps=12))
        self.assertEqual(len(a.probabilities(allx[:3])),3)

if __name__=='__main__':unittest.main()
