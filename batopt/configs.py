"""Default configuration values."""

from __future__ import annotations

from .collision import CollisionConfig
from .evaluate import EvalConfig, PitchConfig
from .params import DEFAULT_PARAM_SPECS
from .swing import default_power_model
from .constants import DEFAULT_WOOD_DENSITY_OZ_IN3, DEFAULT_PIVOT_IN
from .optimize import OptimizationConfig
from .fallbacks import MoiFirstConfig


def default_eval_config() -> EvalConfig:
    collision = CollisionConfig(
        cor=0.52,
        sweet_spot_from_barrel_end_in=6.0,
        sweet_spot_sigma_in=2.5,
        offcenter_sigma_in=0.5,
    )

    pitch = PitchConfig(
        pitch_speed_mean_mph=90.0,
        pitch_speed_std_mph=4.0,
        impact_from_barrel_end_mean_in=5.0,
        impact_from_barrel_end_std_in=2.0,
        offcenter_std_in=0.35,
    )

    return EvalConfig(
        density_oz_in3=DEFAULT_WOOD_DENSITY_OZ_IN3,
        pivot_in=DEFAULT_PIVOT_IN,
        collision=collision,
        pitch=pitch,
        n_samples=2000,
    )


def default_optimization_config(seed: int = 17) -> OptimizationConfig:
    return OptimizationConfig(
        alpha=0.15,
        iterations=40,
        popsize=80,
        elite_frac=0.2,
        seed=seed,
        sigma_scale=0.25,
        min_sigma=0.02,
    )


def default_moi_first_config() -> MoiFirstConfig:
    return MoiFirstConfig(
        moi_min=1650.0,
        moi_max=2100.0,
        samples=600,
        alpha=0.15,
    )


def default_swing_model():
    return default_power_model()


def default_param_specs():
    return DEFAULT_PARAM_SPECS
