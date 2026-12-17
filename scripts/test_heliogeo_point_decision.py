"""Tests for the primary +/-0.5 Kp point decision."""
import unittest
import numpy as np
import pandas as pd
from swxlib.point_decision import optimal_point,tolerance_mass,fit_point_weights,point_metrics,select_point_weights
from swxlib.probability import summarize_mass


class PointDecision(unittest.TestCase):
    def test_maximum_interval_not_median(self):
        p=np.zeros(28); p[0]=0.22; p[6]=0.18; p[7]=0.2; p[18]=0.2; p[19]=0.2
        kp,confidence=optimal_point(p)
        self.assertAlmostEqual(confidence,0.4)
        self.assertAlmostEqual(kp*3,round(kp*3))
        self.assertLessEqual(abs(kp-6.0),1/3+1e-9)
        self.assertAlmostEqual(tolerance_mass(p)[int(round(kp*3))],confidence)

    def test_edges_and_tolerance(self):
        for j in (0,27):
            p=np.eye(28)[j]
            kp,confidence=optimal_point(p)
            self.assertAlmostEqual(kp,j/3)
            self.assertAlmostEqual(confidence,1.)
        p=np.eye(28)[10]
        u=tolerance_mass(p)
        np.testing.assert_array_equal(np.flatnonzero(u),[9,10,11])

    def test_point_weights_validation(self):
        truth=np.array([1.,2.,3.,7.]); good=np.eye(28)[[3,6,9,21]]; bad=np.eye(28)[[24,24,24,0]]
        p=np.stack([good,bad],axis=1)
        w=fit_point_weights(p,truth,[0.3,0.7])
        combined=np.einsum('nmk,m->nk',p,w)
        self.assertAlmostEqual(point_metrics(combined,truth)['kp_accuracy_0_5'],1.)
        self.assertAlmostEqual(w.sum(),1.)
        self.assertTrue((w>=0).all())

    def test_probability_unchanged(self):
        p=np.eye(28)[3]; point=np.eye(28)[21]
        r=summarize_mass(p,point_mass=point)
        self.assertEqual(r['kp'],7.)
        self.assertEqual(r['p_storm'],0.)
        self.assertEqual(r['p_within_0_5_model_estimate'],0.)
        self.assertEqual(r['kp_median'],1.)

    def test_temporal_guard_accepts_only_generalizing_weights(self):
        rng=np.random.default_rng(0)
        n=480
        idx=rng.integers(0,28,n)
        y=idx/3.0
        times=pd.date_range('2023-01-01',periods=n,freq='6h')
        good=np.eye(28)[idx]
        bad=np.eye(28)[(idx+7)%28]
        p=np.stack([bad,good],axis=1)
        w,info=select_point_weights(p,y,[0.7,0.3],times)
        self.assertTrue(info['accepted'])
        self.assertGreater(w[1],0.5)
        self.assertAlmostEqual(point_metrics(np.einsum('nmk,m->nk',p,w),y)['kp_accuracy_0_5'],1.)
        same=np.stack([good,good],axis=1)
        w2,info2=select_point_weights(same,y,[0.7,0.3],times)
        self.assertFalse(info2['accepted'])
        np.testing.assert_allclose(w2,[0.7,0.3])


if __name__=='__main__':
    unittest.main()
