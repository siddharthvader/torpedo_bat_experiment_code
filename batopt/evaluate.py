"""End-to-end evaluation of a bat design."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

from .geometry import BatParams, build_profile, validate_params
from .inertial import compute_inertials, inertials_to_dict
from .swing import SwingModel
from .collision import CollisionConfig, evaluate_ev_distribution


@dataclass
class PitchConfig:
    pitch_speed_mean_mph: float
    pitch_speed_std_mph: float
    impact_from_barrel_end_mean_in: float
    impact_from_barrel_end_std_in: float
    offcenter_std_in: float


@dataclass
class EvalConfig:
    density_oz_in3: float
    pivot_in: float
    collision: CollisionConfig
    pitch: PitchConfig
    n_samples: int


def sample_pitches(
    cfg: PitchConfig,
    barrel_len_in: float,
    bat_length_in: float,
    rng: np.random.Generator,
    n: int,
    pitch_speed_mean_mph: float | None = None,
    pitch_speed_std_mph: float | None = None,
    pitch_speeds_mph: np.ndarray | None = None,
    impact_from_barrel_end_mean_in: float | None = None,
    impact_from_barrel_end_std_in: float | None = None,
    offcenter_std_in: float | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean_speed = cfg.pitch_speed_mean_mph if pitch_speed_mean_mph is None else pitch_speed_mean_mph
    std_speed = cfg.pitch_speed_std_mph if pitch_speed_std_mph is None else pitch_speed_std_mph
    mean_impact = (
        cfg.impact_from_barrel_end_mean_in
        if impact_from_barrel_end_mean_in is None
        else impact_from_barrel_end_mean_in
    )
    std_impact = (
        cfg.impact_from_barrel_end_std_in
        if impact_from_barrel_end_std_in is None
        else impact_from_barrel_end_std_in
    )
    std_offcenter = cfg.offcenter_std_in if offcenter_std_in is None else offcenter_std_in

    if pitch_speeds_mph is not None and len(pitch_speeds_mph) > 0:
        pitch = rng.choice(pitch_speeds_mph, size=n, replace=True)
    else:
        pitch = rng.normal(mean_speed, std_speed, size=n)
        pitch = np.clip(pitch, 60.0, 102.0)

    impact_from_barrel_end = rng.normal(mean_impact, std_impact, size=n)
    impact_from_barrel_end = np.clip(impact_from_barrel_end, 0.0, max(1.0, barrel_len_in + 2.0))

    impacts_x = bat_length_in - impact_from_barrel_end

    # Off-center impact in inches (radial). Use absolute normal.
    offcenter = np.abs(rng.normal(0.0, std_offcenter, size=n))
    return pitch, impacts_x, offcenter


def evaluate_design(
    params: BatParams,
    swing: SwingModel,
    cfg: EvalConfig,
    rng: np.random.Generator,
    pitch_speed_mean_mph: float | None = None,
    pitch_speed_std_mph: float | None = None,
    pitch_speeds_mph: np.ndarray | None = None,
    impact_from_barrel_end_mean_in: float | None = None,
    impact_from_barrel_end_std_in: float | None = None,
    offcenter_std_in: float | None = None,
    bat_speed_std_mph: float | None = None,
    attack_angle_mean_deg: float | None = None,
    attack_angle_std_deg: float | None = None,
    swing_plane_std_deg: float | None = None,
    pitch_approach_angle_deg: float | None = None,
    barrel_ev_min_mph: float = 98.0,
    barrel_la_min_deg: float = 26.0,
    barrel_la_max_deg: float = 30.0,
    hr_ev_mid_mph: float = 95.0,
    hr_ev_scale_mph: float = 2.5,
    hr_la_mean_deg: float = 28.0,
    hr_la_sigma_deg: float = 6.0,
    hr_good_la_pct: float = 0.2,
    la_bucket_edges: list[float] | None = None,
    profile_override: BatProfile | None = None,
    density_override: float | None = None,
) -> Dict[str, object]:
    valid, reason = validate_params(params)
    if not valid:
        return {"ok": False, "reason": reason}

    profile = profile_override if profile_override is not None else build_profile(params)
    density = cfg.density_oz_in3 if density_override is None else density_override
    inertials = compute_inertials(
        params, profile, density_oz_in3=density, pivot_in=cfg.pivot_in
    )
    v_bat = swing.predict_bat_speed_mph(inertials.moi_about_pivot_oz_in2)

    pitch, impacts_x, offcenter = sample_pitches(
        cfg.pitch,
        params.barrel_len_in,
        params.length_in,
        rng,
        cfg.n_samples,
        pitch_speed_mean_mph=pitch_speed_mean_mph,
        pitch_speed_std_mph=pitch_speed_std_mph,
        pitch_speeds_mph=pitch_speeds_mph,
        impact_from_barrel_end_mean_in=impact_from_barrel_end_mean_in,
        impact_from_barrel_end_std_in=impact_from_barrel_end_std_in,
        offcenter_std_in=offcenter_std_in,
    )

    if bat_speed_std_mph and bat_speed_std_mph > 0:
        v_bat_samples = rng.normal(v_bat, bat_speed_std_mph, size=cfg.n_samples)
        v_bat_samples = np.clip(v_bat_samples, 20.0, None)
    else:
        v_bat_samples = v_bat

    # Swing-plane / attack-angle model (optional)
    la_samples = None
    if (
        attack_angle_mean_deg is not None
        or attack_angle_std_deg is not None
        or swing_plane_std_deg is not None
        or pitch_approach_angle_deg is not None
    ):
        attack_mean = 0.0 if attack_angle_mean_deg is None else attack_angle_mean_deg
        attack_std = 0.0 if attack_angle_std_deg is None else attack_angle_std_deg
        plane_std = 0.0 if swing_plane_std_deg is None else swing_plane_std_deg
        pitch_angle = 0.0 if pitch_approach_angle_deg is None else pitch_approach_angle_deg

        attack = rng.normal(attack_mean, attack_std, size=cfg.n_samples)
        plane = rng.normal(0.0, plane_std, size=cfg.n_samples)
        # Relative angle between bat plane and pitch approach
        phi = attack - pitch_angle + plane
        la_samples = phi

        v_bat_samples = v_bat_samples * np.cos(np.deg2rad(phi))
        v_bat_samples = np.maximum(0.0, v_bat_samples)

    ev_data = evaluate_ev_distribution(
        bat_length_in=params.length_in,
        m_bat_oz=inertials.mass_oz,
        moi_pivot_oz_in2=inertials.moi_about_pivot_oz_in2,
        pivot_in=inertials.pivot_in,
        v_bat_mph=v_bat_samples,
        impacts_x_in=impacts_x,
        pitch_speeds_mph=pitch,
        offcenter_in=offcenter,
        cfg=cfg.collision,
    )

    ev = ev_data["ev_mph"]
    mean_ev = float(np.mean(ev))
    p10_ev = float(np.percentile(ev, 10))
    p50_ev = float(np.percentile(ev, 50))
    p90_ev = float(np.percentile(ev, 90))

    barrel_rate = None
    hr_proxy_mean = None
    hr_proxy_good_la = None
    la_bucket_prob = None
    hr_bucket_lik = None
    hr_bucket_contrib = None
    la_bucket_edges_out = None
    la_mean = None
    la_p10 = None
    la_p50 = None
    if la_samples is not None:
        la_mean = float(np.mean(la_samples))
        la_p10 = float(np.percentile(la_samples, 10))
        la_p50 = float(np.percentile(la_samples, 50))
        barrel_mask = (
            (ev >= barrel_ev_min_mph)
            & (la_samples >= barrel_la_min_deg)
            & (la_samples <= barrel_la_max_deg)
        )
        barrel_rate = float(np.mean(barrel_mask))

        # HR-likelihood proxy: smooth EV + LA weighting
        ev_term = 1.0 / (1.0 + np.exp(-(ev - hr_ev_mid_mph) / hr_ev_scale_mph))
        la_term = np.exp(-0.5 * ((la_samples - hr_la_mean_deg) / hr_la_sigma_deg) ** 2)
        hr_proxy_mean = float(np.mean(ev_term * la_term))
        # HR proxy conditional on "good swings" = top LA percentile
        if 0.0 < hr_good_la_pct < 1.0:
            la_threshold = float(np.percentile(la_samples, 100.0 * (1.0 - hr_good_la_pct)))
            good_mask = la_samples >= la_threshold
            if np.any(good_mask):
                hr_proxy_good_la = float(np.mean(ev_term[good_mask]))

        if la_bucket_edges is None:
            la_bucket_edges = [-10, 0, 10, 20, 25, 30, 35, 40, 50]
        edges = np.array(la_bucket_edges, dtype=float)
        la_bucket_edges_out = edges.tolist()
        probs = []
        lik = []
        contrib = []
        for i in range(len(edges) - 1):
            mask = (la_samples >= edges[i]) & (la_samples < edges[i + 1])
            p = float(np.mean(mask))
            probs.append(p)
            if p > 0:
                h = float(np.mean(ev_term[mask]))
            else:
                h = 0.0
            lik.append(h)
            contrib.append(p * h)
        la_bucket_prob = probs
        hr_bucket_lik = lik
        hr_bucket_contrib = contrib

    return {
        "ok": True,
        "params": params,
        "inertials": inertials,
        "v_bat_mph": v_bat,
        "ev_mean_mph": mean_ev,
        "ev_p10_mph": p10_ev,
        "ev_p50_mph": p50_ev,
        "ev_p90_mph": p90_ev,
        "ev_samples": ev,
        "sting_proxy_mean": float(np.mean(ev_data["sting_proxy"])),
        "la_mean_deg": la_mean,
        "la_p10_deg": la_p10,
        "la_p50_deg": la_p50,
        "barrel_rate": barrel_rate,
        "hr_proxy_mean": hr_proxy_mean,
        "hr_proxy_good_la": hr_proxy_good_la,
        "la_bucket_edges": la_bucket_edges_out,
        "la_bucket_prob": la_bucket_prob,
        "hr_bucket_lik": hr_bucket_lik,
        "hr_bucket_contrib": hr_bucket_contrib,
    }


def score_design(ev_mean: float, ev_p10: float, alpha: float) -> float:
    return ev_mean + alpha * ev_p10


def package_result(result: Dict[str, object]) -> Dict[str, object]:
    return {
        "params": result["params"],
        "inertials": inertials_to_dict(result["inertials"]),
        "v_bat_mph": result["v_bat_mph"],
        "ev_mean_mph": result["ev_mean_mph"],
        "ev_p10_mph": result["ev_p10_mph"],
        "ev_p50_mph": result["ev_p50_mph"],
        "ev_p90_mph": result.get("ev_p90_mph"),
        "sting_proxy_mean": result["sting_proxy_mean"],
        "la_mean_deg": result.get("la_mean_deg"),
        "la_p10_deg": result.get("la_p10_deg"),
        "la_p50_deg": result.get("la_p50_deg"),
        "barrel_rate": result.get("barrel_rate"),
        "hr_proxy_mean": result.get("hr_proxy_mean"),
        "hr_proxy_good_la": result.get("hr_proxy_good_la"),
        "la_bucket_edges": result.get("la_bucket_edges"),
        "la_bucket_prob": result.get("la_bucket_prob"),
        "hr_bucket_lik": result.get("hr_bucket_lik"),
        "hr_bucket_contrib": result.get("hr_bucket_contrib"),
    }
