"""Compatibility entry point for the unified causal Kp forecast.

Legacy ensemble artifacts and calibration constants are deliberately not
reused after the temporal data-contract correction.
"""
from .forecast_kp import HORIZONS, CONTEXT, MAX_STEPS, QUANTILE_LEVELS, forecast_kp as _forecast


def forecast_kp(when, **kwargs):
    result = _forecast(when, **kwargs)
    result['legacy_entrypoint'] = 'v2'
    result['ensemble_status'] = 'awaiting_retraining_and_validation'
    return result
