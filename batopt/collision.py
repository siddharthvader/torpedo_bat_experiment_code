"""Collision kernel to estimate exit velocity (EV)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np

from .constants import BALL_MASS_OZ


@dataclass
class CollisionConfig:
    cor: float
    sweet_spot_from_barrel_end_in: float
    sweet_spot_sigma_in: float
    offcenter_sigma_in: float


def effective_mass_oz(m_bat_oz: float, moi_pivot_oz_in2: float, impact_x_from_pivot_in: float) -> float:
    """Effective mass at impact point for a bat rotating about pivot."""
    return 1.0 / (1.0 / max(1e-6, m_bat_oz) + (impact_x_from_pivot_in ** 2) / max(1e-6, moi_pivot_oz_in2))


def collision_efficiency(
    cor: float,
    impact_x_in: float,
    bat_length_in: float,
    sweet_spot_from_barrel_end_in: float,
    sweet_spot_sigma_in: float,
    offcenter_in: float,
    offcenter_sigma_in: float,
) -> float:
    sweet_x = bat_length_in - sweet_spot_from_barrel_end_in
    dx = impact_x_in - sweet_x
    penalty_axial = np.exp(- (dx / sweet_spot_sigma_in) ** 2)
    penalty_offcenter = np.exp(- (offcenter_in / offcenter_sigma_in) ** 2)
    return cor * penalty_axial * penalty_offcenter


def compute_ev_mph(
    v_bat_mph,
    v_pitch_mph,
    m_eff_oz,
    cor_eff,
):
    """1D collision with coefficient of restitution; positive EV away from bat."""
    m_ball = BALL_MASS_OZ
    u_bat = v_bat_mph
    u_ball = -v_pitch_mph

    v_ball = (
        (m_ball - cor_eff * m_eff_oz) / (m_ball + m_eff_oz) * u_ball
        + (1.0 + cor_eff) * m_eff_oz / (m_ball + m_eff_oz) * u_bat
    )
    return np.maximum(0.0, v_ball)


def evaluate_ev_distribution(
    bat_length_in: float,
    m_bat_oz: float,
    moi_pivot_oz_in2: float,
    pivot_in: float,
    v_bat_mph: float,
    impacts_x_in: np.ndarray,
    pitch_speeds_mph: np.ndarray,
    offcenter_in: np.ndarray,
    cfg: CollisionConfig,
) -> Dict[str, np.ndarray]:
    m_eff = effective_mass_oz(m_bat_oz, moi_pivot_oz_in2, impacts_x_in - pivot_in)
    cor_eff = collision_efficiency(
        cfg.cor,
        impacts_x_in,
        bat_length_in,
        cfg.sweet_spot_from_barrel_end_in,
        cfg.sweet_spot_sigma_in,
        offcenter_in,
        cfg.offcenter_sigma_in,
    )
    ev = compute_ev_mph(v_bat_mph, pitch_speeds_mph, m_eff, cor_eff)
    sting = 1.0 - (cor_eff / max(1e-6, cfg.cor))
    return {"ev_mph": ev, "sting_proxy": sting, "cor_eff": cor_eff, "m_eff_oz": m_eff}
