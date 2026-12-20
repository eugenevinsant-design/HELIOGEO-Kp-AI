"""Compatibility entry point; no falsely advertised CME or ensemble inputs."""
from .forecast_kp import HORIZONS, CONTEXT, MAX_STEPS, QUANTILE_LEVELS, forecast_kp as _forecast


def forecast_kp(when, **kwargs):
    result = _forecast(when, **kwargs)
    result['legacy_entrypoint'] = 'v3'
    result['ensemble_status'] = 'awaiting_retraining_and_validation'
    result['donki'] = {'status': 'not_used_pending_causal_integration'}
    return result
