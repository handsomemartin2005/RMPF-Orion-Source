import ast
from pathlib import Path
import sys
import unittest
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from core import position_weights, fit_window_trend, soft_weights
from weighted_loss import sample_weighted_point_loss


class AblationTests(unittest.TestCase):
    def test_existing_position_rules_match_source(self):
        path=Path(__file__).resolve().parents[1] / 'teamB/tools/robusttsf.py'
        tree=ast.parse(path.read_text(encoding='utf-8'))
        node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_cal_anoscore')
        module=ast.Module(body=[node],type_ignores=[])
        ns={'np':np,'ScoreFunc':str}; exec(compile(module,str(path),'exec'),ns)
        err=np.arange(30,dtype=float)
        for variant,func,start in [('tail7','dirac',23),('tail7_exp','exp',23),('uniform','dirac',0)]:
            self.assertAlmostEqual(err@position_weights(variant,30),ns['_cal_anoscore'](err,func,start,30))

    def test_weights_change_gradients_per_sample(self):
        x=torch.tensor([[1.,2.],[3.,4.]],requires_grad=True)
        loss=sample_weighted_point_loss(x*x,x*x,torch.tensor([1.,0.]))
        self.assertAlmostEqual(loss.item(),2.5)
        loss.backward()
        np.testing.assert_allclose(x.grad.numpy(),[[1.,2.],[0.,0.]])

    def test_uniform_weights_preserve_existing_mse(self):
        a=torch.tensor([[1.,4.],[9.,16.]])
        b=torch.tensor([[2.,5.],[8.,12.]])
        self.assertEqual(sample_weighted_point_loss(a,b,[1.,1.]),a.mean()+b.mean())

    def test_invalid_weight_rejected(self):
        with self.assertRaises(ValueError):
            sample_weighted_point_loss(torch.ones(2,3),torch.ones(2,3),[1.,-1.])

    def test_threshold_uses_train_only(self):
        a=np.array([1.,2.,3.,4.,100.]); mask=np.array([1,1,1,0,0],bool)
        w,t=soft_weights(a,mask); a[~mask]=1e8
        w2,t2=soft_weights(a,mask)
        self.assertEqual(t,t2); np.testing.assert_allclose(w[mask],w2[mask])

    def test_score_scaling_invariance(self):
        score=np.arange(1,21,dtype=float); mask=np.arange(20)<12
        np.testing.assert_allclose(soft_weights(score,mask)[0],soft_weights(score*100,mask)[0],atol=1e-10)

    def test_affine_trend_and_spike(self):
        y=np.arange(30,dtype=float)*.1
        np.testing.assert_allclose(fit_window_trend(y),y,atol=1e-7)
        y[15]+=10
        trend=fit_window_trend(y)
        self.assertLess(abs(trend[15]-1.5),1e-6)

    def test_derivative_scaling_matches_original(self):
        from core import _trend_constraints
        from scipy.sparse import coo_matrix,dia_matrix
        from itertools import chain
        path=Path(__file__).resolve().parents[1] / 'src/trendfilter_modify/derivatives.py'
        tree=ast.parse(path.read_text())
        node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='second_derivative_matrix_nes')
        ns={'np':np,'coo_matrix':coo_matrix,'dia_matrix':dia_matrix,'chain':chain}
        exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),ns)
        original=ns['second_derivative_matrix_nes'](np.arange(30)/10,scale_free=True).toarray()
        np.testing.assert_allclose(_trend_constraints(30)[60:88,:30],original,atol=1e-10)

    def test_prepared_partitions_and_common_context(self):
        d=np.load(Path(__file__).parent/'prepared/prepared.npz',allow_pickle=False)
        split=d['splits']; origins=d['origins']
        train=origins[split=='train']; val=origins[split=='validation']; test=origins[split=='test']
        self.assertLess(train.max()+6,val.min())
        self.assertLess(val.max()+6,test.min())
        self.assertTrue(np.all(d['w_none']==1))
        for v in ('uniform','tail7','tail7_exp','linear'):
            self.assertEqual(len(d['w_'+v]),len(origins))
        import json
        context=json.loads((Path(__file__).parent/'prepared/context.json').read_text())
        self.assertNotIn('robust_weight',json.dumps(context))

if __name__=='__main__': unittest.main(verbosity=2)
