"""Forecast contract tests. No network, model download, or GPU required."""
import unittest
import json
import numpy as np
import pandas as pd
from swxlib.forecast_kp import forecast_kp, prepare_context, summarize_quantiles, driver_quantile, _g_level
from swxlib.live_context import parse_gfz_kp, expand_gfz_hourly


class FakePipeline:
    def predict_df(self, df, **kwargs):
        self.context = df.copy()
        idx = pd.date_range(df['timestamp'].iloc[-1]+pd.Timedelta(hours=1), periods=kwargs['prediction_length'], freq='h')
        pred = pd.DataFrame({'timestamp':idx, 'item_id':'kp_forecast', 'target_name':'target'})
        for q in kwargs['quantile_levels']:
            pred[str(q)] = np.linspace(2, 6, len(idx)) + (q-.5)*4
        return pred.iloc[::-1].reset_index(drop=True)


def frame():
    idx = pd.date_range('2024-01-01', periods=540, freq='h')
    raw = pd.DataFrame({'kp':2., 'speed':400., 'density':5., 'bz_gsm':-3., 'bt':6., 'by_gsm':1.}, index=idx)
    raw.loc[idx[514], 'bz_gsm'] = -11.
    return raw


class ForecastTests(unittest.TestCase):
    def test_covariates_and_timestamps(self):
        raw = frame()
        ts = raw.index[515]
        pipe = FakePipeline()
        pred = forecast_kp(ts, frame=raw, pipeline=pipe)
        self.assertEqual(len(pipe.context), 512)
        self.assertEqual(pipe.context['timestamp'].iloc[-1], ts)
        self.assertEqual(pipe.context['bz_gsm'].iloc[-1], -11.)
        self.assertTrue({'bz_gsm','speed','density','bz_roll3','dvsw'}.issubset(pipe.context))
        self.assertTrue(np.isnan(pipe.context['target'].iloc[-1]))
        for h in (3,6,10,24):
            f = pred['horizons'][str(h)]
            self.assertEqual(pd.Timestamp(f['target_time']).tz_localize(None), ts+pd.Timedelta(hours=h))
            self.assertAlmostEqual(f['p_quiet']+f['p_active']+f['p_storm'],1.)
            self.assertLessEqual(f['p_strong'], f['p_storm'])
        self.assertLess(pred['horizons']['3']['kp'],pred['horizons']['24']['kp'])
        json.dumps(pred, allow_nan=False)

    def test_no_future_information(self):
        raw = frame()
        ts = raw.index[515]
        _, a, _, _ = prepare_context(raw,ts)
        changed = raw.copy()
        changed.loc[ts:,['kp','speed','bz_gsm']] = [9.,999.,-99.]
        _, b, _, _ = prepare_context(changed,ts)
        pd.testing.assert_frame_equal(a,b)

    def test_invalid_issue_time(self):
        raw = frame()
        with self.assertRaises(ValueError):
            prepare_context(raw, raw.index[-1]+pd.Timedelta(hours=1))
        with self.assertRaises(ValueError):
            prepare_context(raw, raw.index[-1]-pd.Timedelta(minutes=1))

    def test_quantile_levels_and_atoms(self):
        levels = [.05,.25,.5,.75,.95]
        p = summarize_quantiles(levels,[1,2,3,6,8],.5)
        self.assertEqual(p['kp'],3.)
        atom = summarize_quantiles(levels,[5]*5,.5)
        self.assertEqual(atom['p_storm'],1.)
        self.assertEqual(atom['p_quiet'],0.)
        self.assertEqual(atom['p_strong'],0.)
        self.assertEqual(_g_level(5+2/3),'G1')
        self.assertEqual(driver_quantile(None,None,None)[0],'unknown')

    def test_gfz_column_offset_and_gap(self):
        text = '2024 1 1 1 1.5 100 19 1.0 2.0 3.0 4.0 5.0 6.0 7.0 -1.0'
        s = parse_gfz_kp(text)
        self.assertEqual(s.iloc[0],1.)
        self.assertEqual(len(s),7)
        hours = pd.date_range('2024-01-01',periods=26,freq='h')
        expanded = expand_gfz_hourly(s,hours)
        self.assertEqual(expanded.iloc[2],1.)
        self.assertEqual(expanded.iloc[3],2.)
        self.assertTrue(np.isnan(expanded.iloc[21]))
        self.assertTrue(np.isnan(expanded.iloc[24]))


if __name__ == '__main__':
    unittest.main(verbosity=2)
