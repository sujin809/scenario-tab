"""Fast synthetic checks for the scenario-DAG implementation, independent of real data."""
import unittest
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from node_tilt import tilt_node
from policy import legal,parents

class KernelTest(unittest.TestCase):
    def test_odds_and_support(self):
        rng=np.random.default_rng(1227)
        x=np.tile([0,1],100000).astype(bool)
        q=np.where(x,.35,.22)
        for delta in [np.log(3),-np.log(3)]:
            def draw(idx):
                return np.where(rng.random(len(idx))<q[idx],5,-2)
            vals=tilt_node(draw,x,lambda y:y>0,.48,delta,rng)
            self.assertEqual(set(vals),{5,-2})
            expected=expit(logit(q)+delta*(x-.48))
            for mask in (x,~x):
                self.assertAlmostEqual((vals[mask]>0).mean(),expected[mask].mean(),delta=.006)

    def test_identity_determinism_and_limit(self):
        rng=np.random.default_rng(44)
        ids=np.arange(200)
        evt=ids%2==0
        for shift in (0.,1.,-1.):
            np.testing.assert_array_equal(tilt_node(lambda i:i,evt,lambda y:y%2==0,.5,shift,rng),ids)
        with self.assertRaises(ValueError):
            tilt_node(lambda i:i,evt,lambda y:y>0,.5,1.3,rng)

    def test_order(self):
        self.assertTrue(legal('Credit','BILL_AMT4','PAY_AMT2'))
        self.assertNotIn('BILL_AMT4',parents('Credit','PAY_AMT2'))
        self.assertIn('PAY_AMT4',parents('Credit','PAY_AMT3'))
        for n,x,y in [('Adult','hours-per-week','occupation'),('Credit','PAY_AMT2','PAY_AMT4'),
                      ('Credit','PAY_0','PAY_AMT2'),('Shoppers','Revenue','ExitRates'),
                      ('Adult','age','age'),('Adult','age','income')]:
            self.assertFalse(legal(n,x,y))

    def test_credit_transition_order(self):
        # The revised payment must become visible to the next unaltered draw.
        from unittest.mock import patch
        import adaptive_credit as ac
        history=[]
        class Model:
            def __init__(self,*args):pass
            def draw(self,frame,i):
                history.append(dict(frame.iloc[0]))
                return np.ones(len(frame),int)
        with patch.object(ac,'Dist',Model),patch.object(ac,'Payments',Model):
            sample=ac.prepare(None,np.random.default_rng(0))
            frame=pd.DataFrame({'start':[1]})
            def step(col,x,i,base):
                return x.PAY_AMT4.to_numpy()+4 if col=='PAY_AMT2' else base(x,i)
            sample(frame,{},payment_step=step)
            self.assertEqual(frame.PAY_AMT2.item(),5)
            self.assertTrue(any(row.get('PAY_AMT2')==5 and 'BILL_AMT2' not in row for row in history))
            normal=pd.DataFrame({'start':[1]})
            sample(normal,{})
            self.assertEqual(normal.PAY_AMT2.item(),1)

if __name__=='__main__':unittest.main()
