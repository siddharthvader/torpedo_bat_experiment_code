"""Parameter bounds and helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

from .geometry import BatParams


@dataclass
class ParamSpec:
    name: str
    low: float
    high: float


DEFAULT_PARAM_SPECS: List[ParamSpec] = [
    ParamSpec("length_in", 31.0, 35.0),
    ParamSpec("barrel_len_in", 10.0, 14.0),
    ParamSpec("taper_len_in", 6.0, 12.0),
    ParamSpec("knob_len_in", 0.4, 0.8),
    ParamSpec("handle_radius_in", 0.45, 0.6),
    ParamSpec("barrel_radius_in", 1.05, 1.305),
    ParamSpec("knob_radius_in", 0.75, 1.0),
    ParamSpec("taper_exp", 0.6, 2.2),
    ParamSpec("cup_depth_in", 0.0, 1.0),
]


def vector_to_params(vec: List[float], specs: List[ParamSpec]) -> BatParams:
    values = {spec.name: val for spec, val in zip(specs, vec)}
    return BatParams(**values)


def params_to_vector(params: BatParams, specs: List[ParamSpec]) -> List[float]:
    return [getattr(params, spec.name) for spec in specs]


def clamp_vector(vec: List[float], specs: List[ParamSpec]) -> List[float]:
    return [min(spec.high, max(spec.low, v)) for v, spec in zip(vec, specs)]


def random_vector(rng, specs: List[ParamSpec]) -> List[float]:
    return [rng.uniform(spec.low, spec.high) for spec in specs]


def baseline_params() -> BatParams:
    return BatParams(
        length_in=33.0,
        barrel_len_in=12.5,
        taper_len_in=8.5,
        knob_len_in=0.6,
        handle_radius_in=0.50,
        barrel_radius_in=1.22,
        knob_radius_in=0.85,
        taper_exp=1.1,
        cup_depth_in=0.5,
    )
