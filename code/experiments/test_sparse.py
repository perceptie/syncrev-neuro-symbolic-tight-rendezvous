"""Contract checks for the published inference-only Top-K rule."""
import unittest

import numpy as np

from syncrev.sparse import crop_tasks


class CropTests(unittest.TestCase):
    def setUp(self):
        a=np.zeros((2,20),np.float32)
        a[0,11]=1
        t=np.zeros((6,17),np.float32)
        t[1:,1]=[80,50,3,2,4]
        edges=np.zeros((2,6,14),np.float32)
        edges[0,1:,0]=[1,9,9,8,0]
        edges[0,2:5,13]=1
        edges[0,1,3]=1
        self.o=dict(agent_feats=a,task_feats=t,agent_task_edge=edges,
                    task_mask=np.array([False,True,True,True,True,False]),task_ids=np.array([9,7,6,10,12]))

    def test_boundary_and_inverse(self):
        for k in (4,5,None):
            graph,slots,context=crop_tasks(self.o,k)
            self.assertIs(graph,self.o)
            self.assertIsNone(slots)
        graph,slots,context=crop_tasks(self.o,2)
        np.testing.assert_array_equal(slots,[0,3,4])
        np.testing.assert_array_equal(graph["task_ids"],[6,10])
        np.testing.assert_array_equal(graph["task_mask"],[False,True,True])
        self.assertEqual(context,(80.,True,False))
        np.testing.assert_array_equal(self.o["task_ids"],[9,7,6,10,12])

    def test_inference_batch_restores_actions_without_changing_weights(self):
        import torch
        from syncrev.model import SyncRevPolicy
        from syncrev.sparse import predict_prepared
        torch.set_num_threads(1)
        torch.manual_seed(1707)
        model=SyncRevPolicy("vsr",d_model=32,num_heads=4,num_layers=1).eval()
        obs=dict(self.o,agent_agent_edge=np.zeros((2,2,4),np.float32),query_mask=np.ones(3,bool))
        obs["task_feats"][0,0]=1
        snapshot={k:v.clone() for k,v in model.state_dict().items()}
        full=crop_tasks(obs,None)
        crop=crop_tasks(obs,2)
        actions=predict_prepared(model,[full,crop,crop])
        with torch.inference_mode():
            task,query=model.actor_logits(obs)
        self.assertEqual(actions[0],(int(task.argmax()),int(query.argmax())))
        self.assertEqual(actions[1],actions[2])
        self.assertIn(actions[1][0],(3,4))
        self.assertTrue(all(torch.equal(v,snapshot[k]) for k,v in model.state_dict().items()))

    def test_current_leg_uses_observed_remaining_eta(self):
        self.o["agent_task_edge"][0,:,3]=0
        self.o["agent_task_edge"][0,2,3]=1
        self.o["agent_feats"][0,6]=.25
        _,slots,_=crop_tasks(self.o,1)
        np.testing.assert_array_equal(slots,[0,2])


if __name__=="__main__":
    unittest.main()
