"""Tests for distribution coherence, causal features and convex stacking."""
import unittest
import numpy as np
import pandas as pd
from swx_transformer.config import Config
from swxlib.probability import normalize_mass,summarize_mass,fit_mixture_weights,mix_available,distribution_metrics,fit_threshold
from swxlib.distributional_lgbm import make_features,fit_transition,kp_state,fit_physics,predict_physics


class ProbabilityContracts(unittest.TestCase):
    def test_mass(self):
        p=np.arange(1,29,dtype=float)
        s=summarize_mass(p)
        self.assertAlmostEqual(s['p_quiet']+s['p_active']+s['p_storm'],1.)
        self.assertLessEqual(s['p_strong'],s['p_storm'])
        self.assertLessEqual(s['q05'],s['kp'])
        self.assertLessEqual(s['kp'],s['q95'])
        with self.assertRaises(ValueError):
            normalize_mass(np.zeros(28))

    def test_weights_and_missing(self):
        good=np.eye(28)[[3,12,21,24]]
        bad=np.eye(28)[[27,27,0,0]]
        w=fit_mixture_weights(np.stack([good,bad],axis=1),np.array([1.,4.,7.,8.]))
        self.assertGreater(w[0],0.99)
        p,used=mix_available({'a':good[0]}, {'a':0.4,'b':0.6})
        np.testing.assert_allclose(p,good[0])
        self.assertEqual(used,{'a':1.0})

    def test_transition_unknown(self):
        table=np.asarray(fit_transition([1.,1.,np.nan,7.],[1.,2.,4.,8.]))
        self.assertEqual(table.shape,(29,28))
        np.testing.assert_allclose(table.sum(axis=1),1.)
        self.assertEqual(kp_state([np.nan])[0],28)
        self.assertGreater(table[3,3],0.)

    def test_features_no_future(self):
        ix=pd.date_range('2020-01-01',periods=100,freq='h')
        raw=pd.DataFrame({'kp':np.arange(100)%9,'speed':400.,'density':5.,'bt':7.,'bz_gsm':-5.,'by_gsm':3.,'dst':-20.,'sunspot_number_raw':50.,'solar_flux_f107_raw':120.},index=ix)
        a=make_features(raw,Config())
        changed=raw.copy(); changed.loc[ix[70]:,:]=999.
        b=make_features(changed,Config())
        pd.testing.assert_frame_equal(a.loc[:ix[70]],b.loc[:ix[70]])
        state=fit_physics(a.iloc[10:60],raw['kp'].iloc[10:60])
        pred=predict_physics(a.iloc[60:70],state)
        np.testing.assert_allclose(pred.sum(axis=1),1.)

    def test_metrics_missing_class(self):
        p=np.full((3,28),1/28)
        m=distribution_metrics(p,np.array([1.,2.,3.]),{'5':None,'7':None})
        self.assertIsNone(m['g3']['average_precision'])
        self.assertEqual(m['g1']['positives'],0)

    def test_zero_f1_threshold_is_none(self):
        y=np.array([True]*10+[False]*100)
        self.assertIsNone(fit_threshold(y,np.full(110,0.001)))
        self.assertIsNotNone(fit_threshold(y,np.r_[np.full(10,0.5),np.zeros(100)]))


if __name__=='__main__':
    unittest.main()
