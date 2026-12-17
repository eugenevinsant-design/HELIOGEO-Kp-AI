"""Verification of exact UTC joins and independent Chronos windows."""
import unittest
import numpy as np
import pandas as pd
from swxlib.stacked_ensemble import align_caches,chronos_many,quantiles_to_mass,HORIZONS


class FakeChronos:
    def predict_df(self,frame,**kwargs):
        assert kwargs['cross_learning'] is False
        rows=[]
        for name,part in frame.groupby('item_id'):
            ts=part['timestamp'].max()
            assert len(part)==512
            unavailable=part['timestamp'].dt.floor('3h')+pd.Timedelta(hours=4)>ts
            assert part.loc[unavailable,'target'].isna().all()
            assert (part.loc[~unavailable,'target']==2.0).all()
            for h in range(1,kwargs['prediction_length']+1):
                rows.append({'item_id':name,'timestamp':ts+pd.Timedelta(hours=h),'target_name':'target','0.05':1.0,'0.5':3.0,'0.95':7.0})
        return pd.DataFrame(rows)


class EnsembleContracts(unittest.TestCase):
    def test_exact_timestamp_join(self):
        index=pd.date_range('2023-01-01',periods=5,freq='h').to_numpy(dtype='datetime64[ns]')
        left={'times':index[:4],'horizons':HORIZONS,'truth':np.repeat(np.arange(4)[:,None],4,axis=1),'names':('a',),'probability':np.full((4,4,1,28),1/28)}
        right={'times':index[1:],'horizons':HORIZONS,'truth':np.repeat(np.arange(1,5)[:,None],4,axis=1),'names':('b',),'probability':np.full((4,4,1,28),1/28)}
        joined=align_caches(left,right)
        np.testing.assert_array_equal(joined['times'],index[1:4])
        self.assertEqual(joined['probability'].shape,(3,4,2,28))
        right['truth'][0,0]=9
        with self.assertRaises(ValueError):
            align_caches(left,right)

    def test_quantile_mass_atom(self):
        p=quantiles_to_mass([0.05,0.5,0.95],[7.,7.,7.])
        self.assertAlmostEqual(p[21],1.)
        self.assertAlmostEqual(p.sum(),1.)

    def test_batch_isolation(self):
        idx=pd.date_range('2024-01-01',periods=600,freq='h')
        raw=pd.DataFrame({'kp':2.,'speed':450.,'bz_gsm':-5.,'density':5.},index=idx)
        times=idx[[550,570]]
        p=chronos_many(raw,times,pipeline=FakeChronos(),chunk_size=2)
        self.assertEqual(p.shape,(2,4,28))
        np.testing.assert_allclose(p.sum(axis=-1),1.,atol=1e-6)
        changed=raw.copy(); changed.loc[times[0]:,'kp']=9.
        q=chronos_many(changed,times[:1],pipeline=FakeChronos(),chunk_size=2)
        np.testing.assert_allclose(p[:1],q)


if __name__=='__main__':
    unittest.main()
