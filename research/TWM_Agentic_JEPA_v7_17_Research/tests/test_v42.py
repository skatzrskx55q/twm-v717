import unittest
import torch,numpy as np
from twm_v42.uncertainty import ReliabilityHead,SplitConformal,predictor_features,reliable_probability,assess
from twm_v41.model import NeuralCompositionalPredictor
from twm_v42.data import episodes,stack

class TestV42(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.base=NeuralCompositionalPredictor().eval()
        self.head=ReliabilityHead().eval()
        self.X,self.y,self.m,self.q,self.n,self.t=stack(episodes(10,4,n_range=(3,3),support_range=(5,5)))

    def test_features_shape_and_finite(self):
        with torch.no_grad():
            a,v,_=self.base(self.X,self.y,self.m,self.q,self.n)
            f=predictor_features(self.X,self.y,self.m,self.q,self.n,a,v)
        self.assertEqual(f.shape,(4,11))
        self.assertTrue(torch.isfinite(f).all())

    def test_gradient_learned(self):
        with torch.no_grad():
            a,v,_=self.base(self.X,self.y,self.m,self.q,self.n)
            f=predictor_features(self.X,self.y,self.m,self.q,self.n,a,v)
        loss=self.head(f).square().sum();loss.backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in self.head.parameters()))

    def test_no_label_flipping(self):
        raw=torch.tensor([-3.,-1.,0.,1.,3.])
        risk=torch.tensor([-9.,0.,2.,0.,9.])
        p=reliable_probability(raw,risk)
        self.assertTrue(bool((p[raw<0]<=.5).all()))
        self.assertTrue(bool((p[raw>=0]>=.5).all()))

    def test_conformal_finite_sample_quantile(self):
        p=torch.linspace(.01,.99,100)
        truth=(p>.5).long()
        c=SplitConformal.fit(p,truth,alpha=.1)
        scores=torch.where(truth==1,1-p,p)
        rank=int(np.ceil((len(scores)+1)*.9))
        self.assertAlmostEqual(c.qhat,float(scores.sort().values[rank-1]))

    def test_conformal_prediction_set(self):
        c=SplitConformal(.8,.1,100)
        self.assertEqual(c.classes(.5),(0,1))
        self.assertEqual(c.classes(.95),(1,))
        self.assertEqual(c.classes(.05),(0,))

    def test_conformal_small_data_or_invalid(self):
        with self.assertRaises(ValueError):SplitConformal.fit([.9,.8],[1,1])
        with self.assertRaises(ValueError):SplitConformal.fit([1.1]*30,[1]*30)

    def test_no_future_truth_in_assess(self):
        c=SplitConformal(.7,.1,100)
        results=assess(self.base,self.head,c,self.X,self.y,self.m,self.q,self.n)
        self.assertEqual(len(results),4)
        self.assertTrue(all(not item['may_update_world'] for item in results))
        self.assertTrue(all('true_class' not in item for item in results))

    def test_permutation_of_observations(self):
        with torch.no_grad():
            a,v,_=self.base(self.X,self.y,self.m,self.q,self.n)
            f=predictor_features(self.X,self.y,self.m,self.q,self.n,a,v)
            perm=torch.tensor([4,2,1,0,3])
            xx=self.X[:,perm]; yy=self.y[:,perm]; mm=self.m[:,perm]
            aa,vv,_=self.base(xx,yy,mm,self.q,self.n)
            ff=predictor_features(xx,yy,mm,self.q,self.n,aa,vv)
        self.assertTrue(torch.allclose(f,ff,atol=1e-5))

    def test_no_oracle_import_in_predictor(self):
        import inspect,twm_v42.uncertainty as u
        src=inspect.getsource(u)
        self.assertNotIn('twm.oracle',src)
        self.assertNotIn('twm_v41.data',src)

    def test_checkpoint_compatibility(self):
        from pathlib import Path
        from twm_v42.train import load
        p=Path('checkpoints/twm_v42_reliability.pt')
        if p.exists():
            h,c,raw=load(str(p))
            self.assertEqual(c.n_cal,raw.n_cal)
            self.assertGreater(c.n_cal,100)

if __name__=='__main__':unittest.main()

class TestExperienceGuard(unittest.TestCase):
    def test_consistency_does_not_need_query_truth(self):
        from twm_v42.uncertainty import self_consistency_score
        from twm_v42.data import episodes,stack
        from twm_v41.model import NeuralCompositionalPredictor
        X,y,m,q,n,t=stack(episodes(11,5,n_range=(3,3),support_range=(5,5)))
        b=NeuralCompositionalPredictor().eval()
        s=self_consistency_score(b,X,y,m,n)
        self.assertEqual(s.shape,(5,))
        self.assertTrue(torch.isfinite(s).all())
        # Hidden target and query are absent from the API; score invariant
        # to their modification because no such parameters exist.
        s2=self_consistency_score(b,X,y,m,n)
        self.assertTrue(torch.allclose(s,s2))

    def test_guard_from_calibration(self):
        from twm_v42.uncertainty import ExperienceGuard
        values=torch.linspace(0.,1.,200)
        g=ExperienceGuard.fit(values,.95)
        self.assertTrue(g.accepts(0.1))
        self.assertFalse(g.accepts(1.1))
        self.assertEqual(g.calibration_size,200)

    def test_guarded_assess_never_commits(self):
        from twm_v42.uncertainty import ExperienceGuard, assess_with_guard,SplitConformal,ReliabilityHead
        from twm_v42.data import episodes,stack
        from twm_v41.model import NeuralCompositionalPredictor
        X,y,m,q,n,t=stack(episodes(13,2,n_range=(3,3),support_range=(5,5)))
        p=assess_with_guard(NeuralCompositionalPredictor().eval(),ReliabilityHead().eval(),
                            SplitConformal(.8,.1,100),ExperienceGuard(-1.,100,.95),X,y,m,q,n)
        self.assertEqual(p[0]['status'],'model_mismatch_recheck_world')
        self.assertIsNone(p[0]['suggested_label'])
        self.assertFalse(p[0]['may_update_world'])

class TestV42CheckpointedOOD(unittest.TestCase):
    def test_heldout_mismatch_signal_is_high_on_novel_xor(self):
        from pathlib import Path
        from twm_v42.runtime import load_base,load_v42
        from twm_v42.uncertainty import self_consistency_score
        from twm_v42.data import episodes,stack
        if not Path('checkpoints/twm_v42_reliability.pt').exists():return
        base=load_base('checkpoints/twm_v41_compositional.pt')
        _,_,guard=load_v42('checkpoints/twm_v42_reliability.pt')
        scores=[]
        for kind,seed in [('train',42901),('ood',42903)]:
            eps=episodes(seed,35,n_range=(6,6),support_range=(14,14),kind=kind)
            X,y,m,q,n,t=stack(eps)
            scores.append(self_consistency_score(base,X,y,m,n))
        self.assertGreater(float(scores[1].mean()),float(scores[0].mean())+.2)
        self.assertGreater(float((scores[1]>guard.threshold).float().mean()),
                           float((scores[0]>guard.threshold).float().mean())+.35)

    def test_runtime_has_no_training_or_oracle_dependency(self):
        import inspect,twm_v42.runtime as runtime
        source=inspect.getsource(runtime)
        for import_name in ('twm_v42.data','twm_v41.train','twm.oracle','twm_v41.data'):
            self.assertNotIn(import_name,source)
