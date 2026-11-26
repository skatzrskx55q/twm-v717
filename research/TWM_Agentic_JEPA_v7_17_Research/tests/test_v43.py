"""Independent regression checks for the v4.3 research branch."""
import inspect
import unittest
import numpy as np
import torch
from twm_v41.model import NeuralCompositionalPredictor
from twm_v43.active import ActiveFalsifier,Probe,EpisodicHypotheses,enumerate_unseen,neural_probabilities


class ConstantPredictor(torch.nn.Module):
    def forward(self,X,y,mask,q,n):
        logits=torch.full((X.shape[0],),2.0)
        return logits,torch.zeros_like(logits),logits


class TestActiveFalsifier(unittest.TestCase):
    def setUp(self):
        self.x=np.array([[-1,-1,-1],[-1,1,-1],[1,-1,-1],[1,1,-1],[1,-1,1]],dtype=np.float32)
        self.y=np.array([-1,-1,1,1,-1],dtype=np.float32)
        self.model=ConstantPredictor()

    def test_probes_are_unmeasured(self):
        planner=ActiveFalsifier(self.model,self.x,self.y)
        p=planner.choose()
        self.assertNotIn(p.conditions,list(map(tuple,self.x)))
        self.assertFalse(p.may_update_world)
        self.assertEqual(p.status,'experiment_requested')

    def test_second_probe_requires_measurement(self):
        planner=ActiveFalsifier(self.model,self.x,self.y)
        p=planner.choose()
        with self.assertRaises(RuntimeError):planner.choose()
        with self.assertRaises(ValueError):planner.observe(Probe(p.conditions,0,0,0,0),1)
        self.assertEqual(len(planner.x),len(self.x))

    def test_counterexample_is_measured_not_predicted(self):
        planner=ActiveFalsifier(self.model,self.x,self.y)
        p=planner.choose()
        record=planner.observe(p,-1)
        self.assertTrue(record['model_falsified'])
        self.assertEqual(planner.state()['counterexamples_found'],1)
        self.assertEqual(planner.state()['status'],'hypothesis_challenged')
        self.assertFalse(planner.state()['may_update_world'])

    def test_confirming_observation_does_not_claim_law(self):
        planner=ActiveFalsifier(self.model,self.x,self.y)
        p=planner.choose()
        record=planner.observe(p,1)
        self.assertFalse(record['model_falsified'])
        self.assertEqual(planner.state()['status'],'evidence_insufficient_or_consistent')

    def test_no_observation_fabricated(self):
        planner=ActiveFalsifier(self.model,self.x,self.y)
        _=planner.choose()
        self.assertEqual(len(planner.y),len(self.y))
        self.assertEqual(planner.state()['probes_measured'],0)

    def test_probes_respect_reserved_split(self):
        all_rows=enumerate_unseen(self.x,3)
        allow=all_rows[:2]
        planner=ActiveFalsifier(self.model,self.x,self.y,allowed_probes=allow)
        seen=set()
        for _ in range(2):
            p=planner.choose('random')
            self.assertIn(p.conditions,set(map(tuple,allow)))
            self.assertNotIn(p.conditions,seen)
            seen.add(p.conditions);planner.observe(p,-1)
        self.assertIsNone(planner.choose())

    def test_no_duplicate_support(self):
        with self.assertRaises(ValueError):EpisodicHypotheses(np.concatenate([self.x,self.x[:1]]),np.concatenate([self.y,self.y[:1]]))

    def test_order_of_observations_does_not_change_model(self):
        q=enumerate_unseen(self.x,3)
        a=EpisodicHypotheses(self.x,self.y).predict(q)[0]
        perm=[3,2,4,0,1]
        b=EpisodicHypotheses(self.x[perm],self.y[perm]).predict(q)[0]
        np.testing.assert_allclose(a,b,rtol=1e-7,atol=1e-7)

    def test_permutation_of_variable_axes_keeps_ensemble(self):
        q=enumerate_unseen(self.x,3)
        perm=[2,0,1]
        a=EpisodicHypotheses(self.x,self.y).predict(q)[0]
        b=EpisodicHypotheses(self.x[:,perm],self.y).predict(q[:,perm])[0]
        np.testing.assert_allclose(a,b,rtol=1e-7,atol=1e-7)

    def test_nn_predictions_are_label_free_and_bounded(self):
        q=enumerate_unseen(self.x,3)
        p=neural_probabilities(self.model,self.x,self.y,q)
        self.assertTrue(np.all((p>=0)&(p<=1)))
        self.assertEqual(len(p),len(q))

    def test_validation_no_future_or_oracle_in_module(self):
        from twm_v43 import active
        src=inspect.getsource(active)
        self.assertNotIn('twm_v41.data',src)
        self.assertNotIn('twm.oracle',src)
        self.assertNotIn('make_law(',src)
        self.assertNotIn('true_law',src)

    def test_refuted_base_is_not_used_to_claim_new_effect(self):
        planner=ActiveFalsifier(self.model,self.x,self.y)
        q=enumerate_unseen(self.x,3)[1]
        before=planner.provisional(q)
        self.assertEqual(before['status'],'unverified_proposal')
        probe=planner.choose()
        planner.observe(probe,-1)
        after=planner.provisional(q)
        self.assertEqual(after['status'],'model_falsified_abstain')
        self.assertIsNone(after['suggested_label'])
        self.assertFalse(after['may_update_world'])

    def test_measured_event_is_not_recast_as_future_prediction(self):
        planner=ActiveFalsifier(self.model,self.x,self.y)
        record=planner.provisional(self.x[0])
        self.assertEqual(record['status'],'measured_event')
        self.assertEqual(record['measured_outcome'],-1)
        self.assertIsNone(record['suggested_label'])

    def test_all_proposals_provisional(self):
        for method in ('active','random','uncertainty'):
            planner=ActiveFalsifier(self.model,self.x,self.y,seed=9)
            probe=planner.choose(method)
            self.assertIsInstance(probe,Probe)
            self.assertFalse(probe.may_update_world)

    def test_invalid_external_measurement_rejected(self):
        planner=ActiveFalsifier(self.model,self.x,self.y)
        p=planner.choose()
        with self.assertRaises(ValueError):planner.observe(p,0)
        self.assertEqual(len(planner.y),len(self.y))

    def test_no_new_parameters_claimed_as_trained(self):
        # The planner reuses pretrained v4.1 weights; episodic hypotheses
        # fit their numerical kernel coefficients from in-context observations.
        self.assertTrue(isinstance(self.model,torch.nn.Module))
        self.assertFalse(hasattr(ActiveFalsifier,'trainable_parameters'))

if __name__=='__main__':unittest.main()
