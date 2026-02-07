"""Parametric bat geometry and discretization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

from .constants import MAX_DIAMETER_IN, MAX_LENGTH_IN


@dataclass
class BatParams:
    length_in: float
    barrel_len_in: float
    taper_len_in: float
    knob_len_in: float
    handle_radius_in: float
    barrel_radius_in: float
    knob_radius_in: float
    taper_exp: float
    cup_depth_in: float


@dataclass
class BatProfile:
    x_in: np.ndarray
    r_in: np.ndarray
    handle_len_in: float


DEFAULT_CUP_RADIUS_RATIO = 0.7


def derived_handle_len(params: BatParams) -> float:
    return params.length_in - (
        params.barrel_len_in + params.taper_len_in + params.knob_len_in
    )


def validate_params(params: BatParams) -> Tuple[bool, str]:
    if params.length_in <= 0 or params.length_in > MAX_LENGTH_IN:
        return False, "length_out_of_bounds"
    if params.barrel_radius_in * 2 > MAX_DIAMETER_IN:
        return False, "barrel_diameter_out_of_bounds"
    if params.knob_len_in <= 0:
        return False, "knob_len_out_of_bounds"
    if params.barrel_len_in <= 0 or params.taper_len_in <= 0:
        return False, "barrel_or_taper_len_out_of_bounds"
    handle_len = derived_handle_len(params)
    if handle_len <= 0:
        return False, "handle_len_out_of_bounds"
    if params.handle_radius_in <= 0 or params.handle_radius_in >= params.barrel_radius_in:
        return False, "handle_radius_out_of_bounds"
    if params.knob_radius_in < params.handle_radius_in:
        return False, "knob_radius_out_of_bounds"
    if params.taper_exp <= 0.2 or params.taper_exp > 3.0:
        return False, "taper_exp_out_of_bounds"
    if params.cup_depth_in < 0:
        return False, "cup_depth_out_of_bounds"
    # Avoid cups deeper than barrel length or shorter than 0.25 in (if non-zero)
    if params.cup_depth_in > 0.5 * params.barrel_len_in:
        return False, "cup_depth_too_deep"
    return True, "ok"


def build_profile(params: BatParams, n: int = 300) -> BatProfile:
    """Return radius profile along the bat axis (x=0 at knob end)."""
    handle_len = derived_handle_len(params)

    # Segment boundaries
    x0 = 0.0
    x1 = params.knob_len_in
    x2 = x1 + handle_len
    x3 = x2 + params.taper_len_in
    x4 = x3 + params.barrel_len_in

    x = np.linspace(0.0, params.length_in, n)
    r = np.zeros_like(x)

    # Knob taper: linear from knob radius to handle radius
    mask_knob = (x >= x0) & (x <= x1)
    if np.any(mask_knob):
        t = (x[mask_knob] - x0) / max(1e-6, (x1 - x0))
        r[mask_knob] = params.knob_radius_in + t * (
            params.handle_radius_in - params.knob_radius_in
        )

    # Handle: constant radius
    mask_handle = (x > x1) & (x <= x2)
    r[mask_handle] = params.handle_radius_in

    # Taper: curve from handle to barrel radius
    mask_taper = (x > x2) & (x <= x3)
    if np.any(mask_taper):
        t = (x[mask_taper] - x2) / max(1e-6, (x3 - x2))
        r[mask_taper] = params.handle_radius_in + (
            params.barrel_radius_in - params.handle_radius_in
        ) * (t ** params.taper_exp)

    # Barrel: constant radius
    mask_barrel = (x > x3) & (x <= x4)
    r[mask_barrel] = params.barrel_radius_in

    return BatProfile(x_in=x, r_in=r, handle_len_in=handle_len)


def cup_volume_in3(params: BatParams, cup_radius_ratio: float = DEFAULT_CUP_RADIUS_RATIO) -> float:
    """Approximate cupped end as a conical frustum removal."""
    if params.cup_depth_in <= 0:
        return 0.0
    r_outer = params.barrel_radius_in
    r_inner = params.barrel_radius_in * cup_radius_ratio
    h = params.cup_depth_in
    # Volume of conical frustum
    return (np.pi * h / 3.0) * (r_outer ** 2 + r_outer * r_inner + r_inner ** 2)


def cup_moi_correction(
    params: BatParams,
    density_oz_in3: float,
    cup_radius_ratio: float = DEFAULT_CUP_RADIUS_RATIO,
) -> Dict[str, float]:
    """Approximate mass and axial MOI removal due to cup, located at barrel end."""
    if params.cup_depth_in <= 0:
        return {"mass_oz": 0.0, "moi_about_knob_oz_in2": 0.0, "com_shift_in": 0.0}

    vol = cup_volume_in3(params, cup_radius_ratio)
    mass = vol * density_oz_in3

    # Approximate cup centroid at half depth from barrel end
    x_cup = params.length_in - params.cup_depth_in / 2.0

    # For a frustum, use equivalent solid cylinder radius for MOI estimate
    r_equiv = params.barrel_radius_in * 0.85
    moi_about_knob = mass * (r_equiv ** 2 / 2.0 + x_cup ** 2)

    return {
        "mass_oz": mass,
        "moi_about_knob_oz_in2": moi_about_knob,
        "com_shift_in": x_cup,
    }
