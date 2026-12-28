"""Run with the locked experiment inputs and synthetic outputs available."""
import unittest
import numpy as np
from frames import inputs
from verification import decide,verify

class Checks(unittest.TestCase):
    def test_gate(self):
        ok=[.1,.03,.08]
        self.assertEqual(decide(True,True,'방향 일치',ok,ok)[0],'통과')
        self.assertEqual(decide(False,True,'방향 일치',ok,ok)[0],'제외')
        for change in [dict(anchor=False),dict(independent=False),dict(evidence='방향 불안정'),
                       dict(main=[1,1,0]),dict(extra=[-1,1,1]),dict(extra=[np.nan]*3),dict(main=[.1])]:
            args=dict(structural=True,anchor=True,evidence='방향 일치',main=ok,extra=ok)
            self.assertEqual(decide(**{**args,**change})[0],'보류')

    def test_corrupt_batch(self):
        t,q,draws,s,p=inputs('A','Adult',0,1)
        self.assertEqual(verify('Adult',t,q,draws,s,p)[0]['decision'],'통과')
        bad=draws[0].copy()
        bad.iloc[0]=t[bad.columns].iloc[0]
        r,log=verify('Adult',t,q,[bad,*draws[1:]],s,p)
        self.assertEqual(r['decision'],'제외')
        self.assertEqual(log[0]['copies'],1)
        self.assertEqual(log[0]['invalid'],1)
        self.assertEqual(verify('Adult',t,q,[bad.iloc[:0],*draws[1:]],s,p)[0]['decision'],'제외')

if __name__=='__main__':unittest.main()
