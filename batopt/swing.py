"""Swing speed surrogate models vs MOI."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np


@dataclass
class SwingModel:
    model: str
    params: dict

    def predict_bat_speed_mph(self, moi_about_pivot_oz_in2: float) -> float:
        if self.model == "power":
            v_ref = self.params["v_ref"]
            moi_ref = self.params["moi_ref"]
            beta = self.params["beta"]
            return v_ref * (moi_ref / max(1e-6, moi_about_pivot_oz_in2)) ** beta
        if self.model == "linear":
            v0 = self.params["v0"]
            k = self.params["k"]
            return max(0.0, v0 - k * moi_about_pivot_oz_in2)
        raise ValueError(f"Unknown swing model: {self.model}")


def fit_linear_moi_speed(points: List[Tuple[float, float]]) -> SwingModel:
    """Fit v = v0 - k * moi using least squares."""
    if len(points) < 2:
        raise ValueError("Need at least 2 points to fit linear model")
    moi = np.array([p[0] for p in points])
    v = np.array([p[1] for p in points])
    # Solve for v0 and k
    A = np.vstack([np.ones_like(moi), -moi]).T
    coeff, _, _, _ = np.linalg.lstsq(A, v, rcond=None)
    v0, k = coeff
    return SwingModel("linear", {"v0": float(v0), "k": float(k)})


def default_power_model() -> SwingModel:
    return SwingModel("power", {"v_ref": 70.0, "moi_ref": 1900.0, "beta": 0.18})
