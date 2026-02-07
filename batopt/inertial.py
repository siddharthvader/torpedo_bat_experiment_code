"""Mass properties for a bat profile."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np

from .constants import DEFAULT_PIVOT_IN
from .geometry import BatParams, BatProfile, cup_moi_correction, DEFAULT_CUP_RADIUS_RATIO


@dataclass
class BatInertials:
    mass_oz: float
    balance_point_in: float
    moi_about_pivot_oz_in2: float
    moi_about_knob_oz_in2: float
    pivot_in: float


def compute_inertials(
    params: BatParams,
    profile: BatProfile,
    density_oz_in3: float,
    pivot_in: float = DEFAULT_PIVOT_IN,
    cup_radius_ratio: float = DEFAULT_CUP_RADIUS_RATIO,
) -> BatInertials:
    x = profile.x_in
    r = profile.r_in
    dx = np.gradient(x)

    # Volume and mass per slice
    area = np.pi * r ** 2
    dvol = area * dx
    dm = dvol * density_oz_in3

    mass = dm.sum()
    if mass <= 0:
        raise ValueError("Non-positive mass")

    # Center of mass along axis
    x_com = (x * dm).sum() / mass

    # MOI about knob end (perpendicular to axis)
    moi_about_knob = (dm * (r ** 2 / 2.0 + x ** 2)).sum()

    # MOI about pivot point (parallel axis)
    moi_about_pivot = (dm * (r ** 2 / 2.0 + (x - pivot_in) ** 2)).sum()

    # Subtract cup effect
    cup = cup_moi_correction(params, density_oz_in3, cup_radius_ratio)
    mass -= cup["mass_oz"]
    moi_about_knob -= cup["moi_about_knob_oz_in2"]

    # Recompute COM after cup removal (approx)
    if mass > 0:
        x_com = (x * dm).sum() / (dm.sum())  # pre-cup COM
        # Shift COM slightly toward knob by removing mass at barrel end
        x_com = max(0.0, x_com - (cup["mass_oz"] / max(1e-6, mass)) * (params.length_in - x_com))

    moi_about_pivot = (dm * (r ** 2 / 2.0 + (x - pivot_in) ** 2)).sum() - (
        cup["mass_oz"] * (params.barrel_radius_in ** 2 / 2.0 + (params.length_in - pivot_in) ** 2)
    )

    return BatInertials(
        mass_oz=mass,
        balance_point_in=x_com,
        moi_about_pivot_oz_in2=moi_about_pivot,
        moi_about_knob_oz_in2=moi_about_knob,
        pivot_in=pivot_in,
    )


def inertials_to_dict(inertials: BatInertials) -> Dict[str, float]:
    return {
        "mass_oz": inertials.mass_oz,
        "balance_point_in": inertials.balance_point_in,
        "moi_about_pivot_oz_in2": inertials.moi_about_pivot_oz_in2,
        "moi_about_knob_oz_in2": inertials.moi_about_knob_oz_in2,
        "pivot_in": inertials.pivot_in,
    }
