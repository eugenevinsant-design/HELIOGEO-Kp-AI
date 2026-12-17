"""Compatibility entry point; the only supported training path is causal v2."""
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
from scripts.train_lgbm_full import main

HORIZONS=(3,6,10,24)
KP_MIN,KP_MAX=0.,9.
TOLERANCE=1.5
CLASS_NAMES=['quiet','active','storm']
G_LEVELS={5:'G1',6:'G2',7:'G3',8:'G4',9:'G5'}


def to_class(kp):
    kp=np.asarray(kp,dtype=float)
    if not np.isfinite(kp).all():
        raise ValueError('Unknown Kp cannot be classified')
    return np.where(kp>=5,2,np.where(kp>=4,1,0))


def kp_to_g(kp):
    return G_LEVELS.get(int(np.floor(np.clip(kp,0,9))))


def snap_to_grid(kp):
    return np.clip(np.round(np.asarray(kp)*3)/3,0,9)


if __name__=='__main__':
    main()
