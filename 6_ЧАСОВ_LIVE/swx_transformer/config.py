"""Versioned configuration for the causal probabilistic StormTransformer."""
from dataclasses import dataclass, field

SCHEMA = 'storm_transformer_v2'


@dataclass
class Config:
    data_dir: str = 'data'
    years_train: list[int] = field(default_factory=lambda: list(range(2014, 2023)))
    years_val: list[int] = field(default_factory=lambda: [2023])
    years_test: list[int] = field(default_factory=lambda: [2024, 2025])
    context_length: int = 72
    prediction_horizons: tuple[int, ...] = (1, 3, 6, 10, 24)
    observation_lag_hours: int = 1
    kp_publication_delay_hours: int = 1
    issue_phase_features: bool = False
    min_wind_coverage: float = 0.5
    max_wind_age_hours: int = 6
    d_model: int = 128
    nhead: int = 8
    num_encoder_layers: int = 4
    dim_feedforward: int = 256
    dropout: float = 0.1
    activation: str = 'gelu'
    loss_crps_weight: float = 2.0
    loss_dst_weight: float = 0.3
    loss_focal_weight: float = 0.1
    focal_gamma: float = 2.0
    focal_alpha: float = 0.75
    dst_scale: float = 100.0
    batch_size: int = 64
    learning_rate: float = 2e-4
    weight_decay: float = 1e-4
    epochs: int = 40
    patience: int = 8
    max_grad_norm: float = 1.0
    seed: int = 42
    device: str = 'cuda'
    num_workers: int = 0
    output_dir: str = 'models/transformer_v2'
    smoke: bool = False

    def __post_init__(self):
        self.prediction_horizons = tuple(self.prediction_horizons)
        if not self.prediction_horizons or len(set(self.prediction_horizons)) != len(self.prediction_horizons) or any(h <= 0 or int(h) != h for h in self.prediction_horizons):
            raise ValueError('Expected distinct positive integer horizons')
        if self.context_length < 2 or self.d_model % self.nhead or self.d_model % 2:
            raise ValueError('Invalid context or attention dimensions')
        if self.observation_lag_hours < 1 or self.kp_publication_delay_hours < 0:
            raise ValueError('Invalid observation latency')
        if not 0 < self.min_wind_coverage <= 1 or self.max_wind_age_hours < 0:
            raise ValueError('Invalid context quality constraints')
        if self.dst_scale <= 0 or self.batch_size < 1 or self.epochs < 1 or self.patience < 1:
            raise ValueError('Invalid training configuration')
