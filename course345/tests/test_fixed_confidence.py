"""Regression tests for the first-crossing protocol, with and without a final crossing."""
import unittest
import numpy as np
from study.fixed_confidence import evaluate,stop

class ConfidenceTests(unittest.TestCase):
    def test_first_last_and_fallback(self):
        n=np.array([3,2,1,2])
        p=np.array([.8,.98,.67, .4,.82, .1, .51,.7])
        y=np.array([1,2,4,3])
        pred=np.array([1,2,2, 1,2, 1, 3,3])
        m,t,ok,cross,j=evaluate(n,y,pred,p,.8)
        np.testing.assert_array_equal(t,[1,2,1,2])
        np.testing.assert_array_equal(cross,[True,True,False,False])
        np.testing.assert_array_equal(j,[0,4,5,7])
        self.assertEqual(m['early_rate'],.25)
        self.assertEqual(m['last_cross_rate'],.25)
        self.assertEqual(m['fallback_rate'],.5)
        self.assertEqual(m['accuracy'],.75)
        self.assertEqual(m['cross_accuracy'],1.)
        self.assertEqual(m['fallback_accuracy'],.5)
    def test_no_hits_and_one_stroke(self):
        n=np.ones(3,dtype=int);y=np.arange(3)
        r,*_=evaluate(n,y,y,np.zeros(3),1.)
        self.assertIsNone(r['cross_accuracy'])
        self.assertIsNone(r['early_accuracy'])
        self.assertEqual(r['accuracy'],1.)
        r,*_=evaluate(n,y,y,np.zeros(3),0.)
        self.assertEqual(r['last_cross_rate'],1.)
        self.assertIsNone(r['fallback_accuracy'])
    def test_streaming_equivalence(self):
        rng=np.random.default_rng(1125)
        n=rng.integers(1,30,500)
        p=rng.integers(0,11,n.sum())/10
        last=np.zeros(len(n),int)
        for q in (.0,.5,.8,.95,1.0):
            j,c=stop(n,p,q)
            self.assertTrue((j>=last).all())
            last=j
            for row,(s,k) in enumerate(zip(n.cumsum()-n,n)):
                ix=next((i for i in range(s,s+k) if p[i]>=q),s+k-1)
                self.assertEqual(ix,j[row])
                self.assertEqual(c[row],p[ix]>=q)
    def test_invalid(self):
        for n,p,q in [([0],[],.8),([1],[np.nan],.8),([1],[.5],1.1),([2],[.3],.8)]:
            with self.assertRaises(ValueError):stop(n,p,q)
if __name__=='__main__':unittest.main()
