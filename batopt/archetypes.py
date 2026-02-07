"""Archetype definitions for DOE sweep."""

from __future__ import annotations

from typing import Dict, List

from .geometry import BatParams
from .params import baseline_params


def generate_archetypes() -> Dict[str, BatParams]:
    base = baseline_params()

    archetypes = {
        "balanced_short_barrel": BatParams(
            length_in=33.0,
            barrel_len_in=11.0,
            taper_len_in=9.0,
            knob_len_in=0.6,
            handle_radius_in=0.52,
            barrel_radius_in=1.20,
            knob_radius_in=0.85,
            taper_exp=1.1,
            cup_depth_in=0.6,
        ),
        "balanced_long_barrel": BatParams(
            length_in=33.5,
            barrel_len_in=13.0,
            taper_len_in=8.0,
            knob_len_in=0.6,
            handle_radius_in=0.50,
            barrel_radius_in=1.22,
            knob_radius_in=0.85,
            taper_exp=1.0,
            cup_depth_in=0.5,
        ),
        "end_loaded_long_barrel": BatParams(
            length_in=34.0,
            barrel_len_in=13.5,
            taper_len_in=7.0,
            knob_len_in=0.6,
            handle_radius_in=0.48,
            barrel_radius_in=1.27,
            knob_radius_in=0.85,
            taper_exp=1.4,
            cup_depth_in=0.2,
        ),
        "end_loaded_short_taper": BatParams(
            length_in=33.5,
            barrel_len_in=12.5,
            taper_len_in=6.5,
            knob_len_in=0.6,
            handle_radius_in=0.47,
            barrel_radius_in=1.26,
            knob_radius_in=0.85,
            taper_exp=1.6,
            cup_depth_in=0.2,
        ),
        "cupped_balanced": BatParams(
            length_in=33.0,
            barrel_len_in=12.0,
            taper_len_in=8.0,
            knob_len_in=0.6,
            handle_radius_in=0.50,
            barrel_radius_in=1.22,
            knob_radius_in=0.85,
            taper_exp=1.0,
            cup_depth_in=0.9,
        ),
        "uncupped_end_loaded": BatParams(
            length_in=34.0,
            barrel_len_in=13.0,
            taper_len_in=7.5,
            knob_len_in=0.6,
            handle_radius_in=0.48,
            barrel_radius_in=1.28,
            knob_radius_in=0.85,
            taper_exp=1.3,
            cup_depth_in=0.0,
        ),
        "thick_handle_balanced": BatParams(
            length_in=33.0,
            barrel_len_in=12.0,
            taper_len_in=8.5,
            knob_len_in=0.6,
            handle_radius_in=0.58,
            barrel_radius_in=1.22,
            knob_radius_in=0.90,
            taper_exp=0.9,
            cup_depth_in=0.5,
        ),
        "thin_handle_end_loaded": BatParams(
            length_in=33.5,
            barrel_len_in=12.5,
            taper_len_in=7.0,
            knob_len_in=0.6,
            handle_radius_in=0.46,
            barrel_radius_in=1.27,
            knob_radius_in=0.85,
            taper_exp=1.5,
            cup_depth_in=0.3,
        ),
    }

    return archetypes
