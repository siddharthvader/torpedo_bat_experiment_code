#!/usr/bin/env python3
"""Torpedo-style bat experiment using Statcast (pybaseball)."""

from __future__ import annotations

import argparse
import math
import os
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from pybaseball import playerid_lookup, statcast_batter

from batopt.constants import DEFAULT_WOOD_DENSITY_OZ_IN3, MAX_DIAMETER_IN
from batopt.geometry import BatParams, build_profile, validate_params
from batopt.inertial import compute_inertials
from batopt.swing import SwingModel
from batopt.evaluate import evaluate_design, score_design
from batopt.geometry import BatProfile, derived_handle_len

BALL_RADIUS_IN = 1.45

SWING_DESCRIPTIONS = {
    "swinging_strike",
    "swinging_strike_blocked",
    "foul",
    "foul_tip",
    "foul_bunt",
    "foul_pitchout",
    "in_play",
    "hit_into_play",
    "hit_into_play_no_out",
    "hit_into_play_score",
    "in_play_out",
    "in_play_no_out",
    "in_play_score",
}

CONTACT_DESCRIPTIONS = {
    "foul",
    "foul_tip",
    "foul_bunt",
    "foul_pitchout",
    "in_play",
    "hit_into_play",
    "hit_into_play_no_out",
    "hit_into_play_score",
    "in_play_out",
    "in_play_no_out",
    "in_play_score",
}


@dataclass
class PlayerData:
    name: str
    mlb_id: int
    swings: pd.DataFrame
    contact_rate: float
    bat_speed_mean: float
    bat_speed_std: float
    la_mean: float
    la_std: float
    pitch_speed_samples: np.ndarray


@dataclass
class BatDesign:
    name: str
    params: BatParams
    profile_x: np.ndarray
    profile_r: np.ndarray


def latest_season_year() -> int:
    # Use last completed season (current year - 1)
    return datetime.now().year - 1


def fetch_player(name: str, year: int) -> PlayerData:
    parts = name.split()
    if len(parts) < 2:
        raise ValueError(f"Name must be 'First Last': {name}")
    first, last = " ".join(parts[:-1]), parts[-1]

    lookup = playerid_lookup(last, first)
    if lookup.empty:
        # fallback: search by last name and match first name substring
        lookup = playerid_lookup(last, "")
        if lookup.empty:
            raise ValueError(f"No player found for {name}")
        first_norm = first.lower().replace(".", "")
        lookup = lookup[lookup["name_first"].fillna("").str.lower().str.contains(first_norm)]
        if lookup.empty:
            raise ValueError(f"No player found for {name}")
    mlb_id = int(lookup.iloc[0]["key_mlbam"])

    start = f"{year}-03-01"
    end = f"{year}-11-30"
    data = statcast_batter(start_dt=start, end_dt=end, player_id=mlb_id)
    if data.empty:
        raise ValueError(f"No Statcast data for {name} in {year}")

    swings = data[data["description"].isin(SWING_DESCRIPTIONS)].copy()
    if swings.empty:
        raise ValueError(f"No swings found for {name} in {year}")

    contact = swings[swings["description"].isin(CONTACT_DESCRIPTIONS)]
    contact_rate = float(len(contact) / max(1, len(swings)))

    bat_speed = swings.get("bat_speed")
    if bat_speed is None:
        bat_speed_mean = 70.0
        bat_speed_std = 2.0
    else:
        bat_speed_vals = bat_speed.dropna()
        if bat_speed_vals.empty:
            bat_speed_mean = 70.0
            bat_speed_std = 2.0
        else:
            bat_speed_mean = float(bat_speed_vals.mean())
            bat_speed_std = float(bat_speed_vals.std(ddof=0)) if len(bat_speed_vals) > 1 else 2.0

    # Launch angle stats from batted-ball events
    batted = data.dropna(subset=["launch_speed"])
    la_vals = batted.get("launch_angle")
    if la_vals is None or la_vals.dropna().empty:
        la_mean = 12.0
        la_std = 8.0
    else:
        la_vals = la_vals.dropna()
        la_mean = float(la_vals.mean())
        la_std = float(la_vals.std(ddof=0)) if len(la_vals) > 1 else 8.0
        la_std = max(3.0, min(15.0, la_std))

    pitch_speed = swings["release_speed"].dropna().values
    if pitch_speed.size == 0:
        pitch_speed = data["release_speed"].dropna().values
    if pitch_speed.size == 0:
        pitch_speed = np.array([92.0])

    return PlayerData(
        name=name,
        mlb_id=mlb_id,
        swings=swings,
        contact_rate=contact_rate,
        bat_speed_mean=bat_speed_mean,
        bat_speed_std=bat_speed_std,
        la_mean=la_mean,
        la_std=la_std,
        pitch_speed_samples=pitch_speed,
    )


def base_bat_params() -> BatParams:
    return BatParams(
        length_in=33.5,
        barrel_len_in=12.5,
        taper_len_in=8.5,
        knob_len_in=0.6,
        handle_radius_in=0.50,
        barrel_radius_in=1.22,
        knob_radius_in=0.85,
        taper_exp=1.1,
        cup_depth_in=0.5,
    )


def apply_bulge(
    params: BatParams,
    center_from_barrel_end_in: float,
    width_in: float,
    amplitude_in: float,
) -> Tuple[np.ndarray, np.ndarray]:
    profile = build_profile(params, n=400)
    x = profile.x_in.copy()
    r = profile.r_in.copy()
    barrel_start = params.length_in - params.barrel_len_in

    center = params.length_in - center_from_barrel_end_in
    gauss = np.exp(-0.5 * ((x - center) / max(1e-6, width_in)) ** 2)

    mask = x >= barrel_start
    r[mask] = r[mask] + amplitude_in * gauss[mask]

    max_r = MAX_DIAMETER_IN / 2.0
    r = np.minimum(r, max_r)
    return x, r


def compute_sigma_from_contact_rate(contact_rate: float, r_eff: float) -> float:
    # Solve for sigma in contact_rate = erf(r_eff / (sqrt(2) * sigma))
    # Use binary search on sigma
    target = max(1e-6, min(0.999, contact_rate))
    lo, hi = 0.01, 5.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        val = math.erf(r_eff / (math.sqrt(2) * mid))
        if val < target:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def estimate_contact_rate(profile_x, profile_r, impact_mean_from_barrel_end, impact_sigma, sigma_miss) -> float:
    rng = np.random.default_rng(42)
    n = 2000
    impacts = rng.normal(impact_mean_from_barrel_end, impact_sigma, size=n)
    impacts = np.clip(impacts, 0.0, 12.0)
    x = profile_x
    r = profile_r
    # map to radius at impact locations
    impact_x = x[-1] - impacts
    r_eff = np.interp(impact_x, x, r) + BALL_RADIUS_IN
    probs = [math.erf(re / (math.sqrt(2) * sigma_miss)) for re in r_eff]
    return float(np.mean(probs))


def build_designs(
    params: BatParams,
    centers: List[float] | None = None,
    widths: List[float] | None = None,
    amps: List[float] | None = None,
) -> List[BatDesign]:
    designs = []
    base_profile = build_profile(params, n=400)
    designs.append(BatDesign("baseline", params, base_profile.x_in, base_profile.r_in))

    centers = centers or [2.0, 4.0, 6.0, 8.0]
    widths = widths or [1.0, 2.0]
    amps = amps or [0.02, 0.04, 0.06]

    for c in centers:
        for w in widths:
            for a in amps:
                x, r = apply_bulge(params, c, w, a)
                name = f"bulge_c{c:.0f}_w{w:.0f}_a{int(a*1000):03d}"
                designs.append(BatDesign(name, params, x, r))

    return designs


def infer_hotspot_from_batted(
    batted: pd.DataFrame,
    params: BatParams,
    baseline_profile: BatDesign,
    pivot_in: float = 6.0,
    cor: float = 0.52,
) -> Tuple[float, float]:
    if batted.empty:
        return 5.0, 1.5

    profile = build_profile_override(params, baseline_profile.profile_x, baseline_profile.profile_r)
    inert = compute_inertials(params, profile, DEFAULT_WOOD_DENSITY_OZ_IN3, pivot_in=pivot_in)
    m_bat = inert.mass_oz
    moi = inert.moi_about_pivot_oz_in2

    impacts = []
    for _, row in batted.iterrows():
        v = float(row["launch_speed"])
        v_pitch = float(row["release_speed"])
        v_bat = float(row["bat_speed"])
        u_ball = -v_pitch
        u_bat = v_bat
        denom = (v + cor * u_ball - (1.0 + cor) * u_bat)
        if abs(denom) < 1e-6:
            continue
        m_eff = (BALL_MASS_OZ := 5.0) * (u_ball - v) / denom
        if m_eff <= 0:
            continue
        inv = (1.0 / m_eff) - (1.0 / m_bat)
        if inv <= 0:
            continue
        x = math.sqrt(moi * inv)
        x_loc = x + pivot_in
        if x_loc < (params.length_in - params.barrel_len_in) or x_loc > params.length_in:
            continue
        impact_from_barrel_end = params.length_in - x_loc
        impacts.append(impact_from_barrel_end)

    if len(impacts) < 50:
        return 5.0, 1.5
    impacts = np.array(impacts)
    mean = float(np.mean(impacts))
    std = float(np.std(impacts))
    std = max(0.75, min(3.0, std))
    mean = float(np.clip(mean, 1.0, params.barrel_len_in - 1.0))
    return mean, std


def infer_hotspot_from_statcast(
    player: PlayerData,
    params: BatParams,
    baseline_profile: BatDesign,
    pivot_in: float = 6.0,
    cor: float = 0.52,
) -> Tuple[float, float]:
    data = player.swings
    batted = data.dropna(subset=["launch_speed", "release_speed", "bat_speed"])
    return infer_hotspot_from_batted(batted, params, baseline_profile, pivot_in=pivot_in, cor=cor)


def build_profile_override(params: BatParams, x: np.ndarray, r: np.ndarray) -> BatProfile:
    return BatProfile(x_in=x, r_in=r, handle_len_in=derived_handle_len(params))


def make_cfg(
    density: float,
    impact_mean: float,
    impact_sigma: float,
    n_samples: int,
    cor: float,
):
    return type(
        "C",
        (),
        {
            "density_oz_in3": density,
            "pivot_in": 6.0,
            "collision": type(
                "D",
                (),
                {
                    "cor": cor,
                    "sweet_spot_from_barrel_end_in": 6.0,
                    "sweet_spot_sigma_in": 2.5,
                    "offcenter_sigma_in": 0.5,
                },
            )(),
            "pitch": type(
                "P",
                (),
                {
                    "pitch_speed_mean_mph": 92.0,
                    "pitch_speed_std_mph": 0.0,
                    "impact_from_barrel_end_mean_in": impact_mean,
                    "impact_from_barrel_end_std_in": impact_sigma,
                    "offcenter_std_in": 0.35,
                },
            )(),
            "n_samples": n_samples,
        },
    )()


def simulate_design(
    params: BatParams,
    profile: BatProfile,
    density_scaled: float,
    swing: SwingModel,
    impact_mean: float,
    impact_sigma: float,
    player: PlayerData,
    n_samples: int,
    rng: np.random.Generator,
    cor: float = 0.52,
) -> Dict[str, object]:
    cfg = make_cfg(density_scaled, impact_mean, impact_sigma, n_samples, cor)
    return evaluate_design(
        params,
        swing,
        cfg=cfg,
        rng=rng,
        pitch_speeds_mph=player.pitch_speed_samples,
        impact_from_barrel_end_mean_in=impact_mean,
        impact_from_barrel_end_std_in=impact_sigma,
        offcenter_std_in=0.35,
        bat_speed_std_mph=player.bat_speed_std,
        attack_angle_mean_deg=player.la_mean + 5.0,
        attack_angle_std_deg=player.la_std,
        swing_plane_std_deg=2.0,
        pitch_approach_angle_deg=-5.0,
        profile_override=profile,
        density_override=density_scaled,
    )


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("--year", type=int, default=latest_season_year())
    parser.add_argument("--out", default="outputs/torpedo")
    parser.add_argument("--n-main", type=int, default=8000)
    parser.add_argument("--bootstrap", type=int, default=200)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--n-sens", type=int, default=3000)
    parser.add_argument("--skip-bootstrap", action="store_true")
    parser.add_argument("--skip-sensitivity", action="store_true")
    args = parser.parse_args()

    out_dir = args.out
    os.makedirs(out_dir, exist_ok=True)

    players = ["Rafael Devers", "Willy Adames", "Jung Hoo Lee"]
    print(f"Fetching Statcast data for {args.year}...")

    rows = []
    summary = []
    bootstrap_rows = []
    bootstrap_summary = []
    sensitivity_rows = []
    sensitivity_summary = []

    for name in players:
        player = fetch_player(name, args.year)
        params = base_bat_params()

        base_prof = build_profile(params, n=400)
        base_profile = BatDesign("baseline", params, base_prof.x_in, base_prof.r_in)
        impact_mean, impact_sigma = infer_hotspot_from_statcast(player, params, base_profile)
        centers = [impact_mean + d for d in [-2.0, -1.0, 0.0, 1.0, 2.0]]
        centers = [float(np.clip(c, 1.0, params.barrel_len_in - 1.0)) for c in centers]
        centers = sorted(list({round(c, 2) for c in centers}))
        designs = build_designs(params, centers=centers)
        # Estimate mean effective radius around the assumed contact band
        rng_tmp = np.random.default_rng(7)
        impacts_tmp = rng_tmp.normal(impact_mean, impact_sigma, size=1000)
        impacts_tmp = np.clip(impacts_tmp, 0.0, 12.0)
        impact_x_tmp = base_profile.profile_x[-1] - impacts_tmp
        r_eff_mean = np.mean(np.interp(impact_x_tmp, base_profile.profile_x, base_profile.profile_r)) + BALL_RADIUS_IN
        sigma_miss = compute_sigma_from_contact_rate(player.contact_rate, r_eff_mean)

        # Swing model: calibrate to baseline MOI
        baseline_profile = build_profile_override(params, base_profile.profile_x, base_profile.profile_r)
        baseline_inertials = compute_inertials(params, baseline_profile, DEFAULT_WOOD_DENSITY_OZ_IN3, pivot_in=6.0)
        swing = SwingModel(
            "power",
            {
                "v_ref": player.bat_speed_mean,
                "moi_ref": baseline_inertials.moi_about_pivot_oz_in2,
                "beta": 0.18,
            },
        )

        # Evaluate designs
        best = {"preserve": None, "plus2": None}
        for d in designs:
            prof = build_profile_override(params, d.profile_x, d.profile_r)
            mass_raw = compute_inertials(params, prof, DEFAULT_WOOD_DENSITY_OZ_IN3, pivot_in=6.0).mass_oz
            for mode in ["preserve", "plus2"]:
                if mode == "preserve":
                    density_scaled = DEFAULT_WOOD_DENSITY_OZ_IN3 * (baseline_inertials.mass_oz / mass_raw)
                else:
                    max_mass = baseline_inertials.mass_oz + 2.0
                    if mass_raw > max_mass:
                        density_scaled = DEFAULT_WOOD_DENSITY_OZ_IN3 * (max_mass / mass_raw)
                    else:
                        density_scaled = DEFAULT_WOOD_DENSITY_OZ_IN3

                inertials = compute_inertials(params, prof, density_scaled, pivot_in=6.0)
                v_bat = swing.predict_bat_speed_mph(inertials.moi_about_pivot_oz_in2)

                # Estimate contact rate based on radius and sigma_miss
                contact_rate = estimate_contact_rate(d.profile_x, d.profile_r, impact_mean, impact_sigma, sigma_miss)

                # EV simulation (use player pitch speeds)
                rng = np.random.default_rng(123)
                res = simulate_design(
                    params,
                    prof,
                    density_scaled,
                    swing,
                    impact_mean,
                    impact_sigma,
                    player,
                    args.n_main,
                    rng,
                    cor=0.52,
                )

                score = score_design(res["ev_mean_mph"], res["ev_p10_mph"], 0.15)
                row = {
                    "player": name,
                    "design": d.name,
                    "mass_mode": mode,
                    "contact_rate": contact_rate,
                    "ev_mean": res["ev_mean_mph"],
                    "ev_p10": res["ev_p10_mph"],
                    "ev_p90": res["ev_p90_mph"],
                    "hr_proxy_good_la": res.get("hr_proxy_good_la"),
                    "moi": inertials.moi_about_pivot_oz_in2,
                    "bat_speed": v_bat,
                    "score": score,
                }
                rows.append(row)

                if best[mode] is None or score > best[mode]["score"]:
                    best[mode] = row

        # Baseline comparison
        for mode in ["preserve", "plus2"]:
            base_row = next(
                r for r in rows if r["player"] == name and r["design"] == "baseline" and r["mass_mode"] == mode
            )
            best_row = best[mode]
            summary.append(
                {
                    "player": name,
                    "mass_mode": mode,
                    "impact_mean": impact_mean,
                    "impact_sigma": impact_sigma,
                    "baseline_ev": base_row["ev_mean"],
                    "best_ev": best_row["ev_mean"],
                    "delta_ev": best_row["ev_mean"] - base_row["ev_mean"],
                    "baseline_p10": base_row["ev_p10"],
                    "best_p10": best_row["ev_p10"],
                    "delta_p10": best_row["ev_p10"] - base_row["ev_p10"],
                    "baseline_p90": base_row["ev_p90"],
                    "best_p90": best_row["ev_p90"],
                    "delta_p90": best_row["ev_p90"] - base_row["ev_p90"],
                    "baseline_contact": base_row["contact_rate"],
                    "best_contact": best_row["contact_rate"],
                    "delta_contact": best_row["contact_rate"] - base_row["contact_rate"],
                    "baseline_hr": base_row.get("hr_proxy_good_la"),
                    "best_hr": best_row.get("hr_proxy_good_la"),
                    "delta_hr": (best_row.get("hr_proxy_good_la") or 0) - (base_row.get("hr_proxy_good_la") or 0),
                    "best_design": best_row["design"],
                }
            )

        # Torpedo design at per-player hotspot (for CIs + sensitivity)
        torpedo_x, torpedo_r = apply_bulge(params, impact_mean, 2.0, 0.06)
        torpedo_design = BatDesign("torpedo", params, torpedo_x, torpedo_r)

        if not args.skip_bootstrap and args.bootstrap > 0:
            batted_full = player.swings.dropna(subset=["launch_speed", "release_speed", "bat_speed"])
            swings_full = player.swings
            swing_idx = np.arange(len(swings_full))
            batted_idx = np.arange(len(batted_full)) if len(batted_full) > 0 else np.array([])

            for b in range(args.bootstrap):
                rng_bs = np.random.default_rng(1000 + b)
                sample_swings = swings_full.iloc[rng_bs.choice(swing_idx, size=len(swings_full), replace=True)]
                if len(batted_full) > 0:
                    sample_batted = batted_full.iloc[
                        rng_bs.choice(batted_idx, size=len(batted_full), replace=True)
                    ]
                else:
                    sample_batted = batted_full

                bat_speed_vals = sample_swings.get("bat_speed")
                if bat_speed_vals is None or bat_speed_vals.dropna().empty:
                    bs_mean, bs_std = 70.0, 2.0
                else:
                    vals = bat_speed_vals.dropna()
                    bs_mean = float(vals.mean())
                    bs_std = float(vals.std(ddof=0)) if len(vals) > 1 else 2.0

                la_vals = sample_batted.get("launch_angle")
                if la_vals is None or la_vals.dropna().empty:
                    la_mean, la_std = 12.0, 8.0
                else:
                    vals = la_vals.dropna()
                    la_mean = float(vals.mean())
                    la_std = float(vals.std(ddof=0)) if len(vals) > 1 else 8.0
                    la_std = max(3.0, min(15.0, la_std))

                pitch_vals = sample_swings.get("release_speed")
                if pitch_vals is None or pitch_vals.dropna().empty:
                    pitch_vals = swings_full.get("release_speed")
                pitch_samples = (
                    pitch_vals.dropna().values if pitch_vals is not None and not pitch_vals.dropna().empty else np.array([92.0])
                )

                sim_player = type(
                    "SimPlayer",
                    (),
                    {
                        "bat_speed_std": bs_std,
                        "la_mean": la_mean,
                        "la_std": la_std,
                        "pitch_speed_samples": pitch_samples,
                    },
                )()

                impact_mean_bs, impact_sigma_bs = infer_hotspot_from_batted(
                    sample_batted, params, base_profile, pivot_in=6.0, cor=0.52
                )

                # update torpedo center for bootstrap sample
                torpedo_x_bs, torpedo_r_bs = apply_bulge(params, impact_mean_bs, 2.0, 0.06)
                torpedo_prof_bs = build_profile_override(params, torpedo_x_bs, torpedo_r_bs)
                base_prof_bs = baseline_profile

                swing_bs = SwingModel(
                    "power",
                    {
                        "v_ref": bs_mean,
                        "moi_ref": baseline_inertials.moi_about_pivot_oz_in2,
                        "beta": 0.18,
                    },
                )

                for mode in ["preserve", "plus2"]:
                    base_mass_raw = baseline_inertials.mass_oz
                    tor_mass_raw = compute_inertials(
                        params, torpedo_prof_bs, DEFAULT_WOOD_DENSITY_OZ_IN3, pivot_in=6.0
                    ).mass_oz
                    if mode == "preserve":
                        base_density = DEFAULT_WOOD_DENSITY_OZ_IN3
                        tor_density = DEFAULT_WOOD_DENSITY_OZ_IN3 * (base_mass_raw / tor_mass_raw)
                    else:
                        max_mass = base_mass_raw + 2.0
                        base_density = DEFAULT_WOOD_DENSITY_OZ_IN3
                        if tor_mass_raw > max_mass:
                            tor_density = DEFAULT_WOOD_DENSITY_OZ_IN3 * (max_mass / tor_mass_raw)
                        else:
                            tor_density = DEFAULT_WOOD_DENSITY_OZ_IN3

                    rng_base = np.random.default_rng(2000 + b)
                    rng_tor = np.random.default_rng(2000 + b)
                    base_res = simulate_design(
                        params,
                        base_prof_bs,
                        base_density,
                        swing_bs,
                        impact_mean_bs,
                        impact_sigma_bs,
                        sim_player,
                        args.n_boot,
                        rng_base,
                        cor=0.52,
                    )
                    tor_res = simulate_design(
                        params,
                        torpedo_prof_bs,
                        tor_density,
                        swing_bs,
                        impact_mean_bs,
                        impact_sigma_bs,
                        sim_player,
                        args.n_boot,
                        rng_tor,
                        cor=0.52,
                    )

                    bootstrap_rows.append(
                        {
                            "player": name,
                            "mass_mode": mode,
                            "boot": b,
                            "delta_ev": tor_res["ev_mean_mph"] - base_res["ev_mean_mph"],
                            "delta_p10": tor_res["ev_p10_mph"] - base_res["ev_p10_mph"],
                            "delta_p90": tor_res["ev_p90_mph"] - base_res["ev_p90_mph"],
                            "delta_hr": (tor_res.get("hr_proxy_good_la") or 0)
                            - (base_res.get("hr_proxy_good_la") or 0),
                        }
                    )

            df_boot = pd.DataFrame(bootstrap_rows)
            if not df_boot.empty:
                for mode in ["preserve", "plus2"]:
                    dfm = df_boot[(df_boot["player"] == name) & (df_boot["mass_mode"] == mode)]
                    if dfm.empty:
                        continue
                    def ci(x):
                        return float(np.percentile(x, 2.5)), float(np.percentile(x, 50)), float(np.percentile(x, 97.5))

                    ev_ci = ci(dfm["delta_ev"].values)
                    p10_ci = ci(dfm["delta_p10"].values)
                    p90_ci = ci(dfm["delta_p90"].values)
                    hr_ci = ci(dfm["delta_hr"].values)
                    bootstrap_summary.append(
                        {
                            "player": name,
                            "mass_mode": mode,
                            "delta_ev_ci_lo": ev_ci[0],
                            "delta_ev_ci_mid": ev_ci[1],
                            "delta_ev_ci_hi": ev_ci[2],
                            "delta_p10_ci_lo": p10_ci[0],
                            "delta_p10_ci_mid": p10_ci[1],
                            "delta_p10_ci_hi": p10_ci[2],
                            "delta_p90_ci_lo": p90_ci[0],
                            "delta_p90_ci_mid": p90_ci[1],
                            "delta_p90_ci_hi": p90_ci[2],
                            "delta_hr_ci_lo": hr_ci[0],
                            "delta_hr_ci_mid": hr_ci[1],
                            "delta_hr_ci_hi": hr_ci[2],
                        }
                    )

        if not args.skip_sensitivity:
            cor_grid = [0.49, 0.52, 0.55]
            beta_grid = [0.14, 0.18, 0.22]
            sigma_scale = [0.8, 1.0, 1.2]
            tor_prof = build_profile_override(params, torpedo_design.profile_x, torpedo_design.profile_r)
            for cor in cor_grid:
                for beta in beta_grid:
                    for s_scale in sigma_scale:
                        impact_sigma_s = impact_sigma * s_scale
                        swing_s = SwingModel(
                            "power",
                            {
                                "v_ref": player.bat_speed_mean,
                                "moi_ref": baseline_inertials.moi_about_pivot_oz_in2,
                                "beta": beta,
                            },
                        )
                        for mode in ["preserve", "plus2"]:
                            tor_mass_raw = compute_inertials(
                                params, tor_prof, DEFAULT_WOOD_DENSITY_OZ_IN3, pivot_in=6.0
                            ).mass_oz
                            if mode == "preserve":
                                base_density = DEFAULT_WOOD_DENSITY_OZ_IN3
                                tor_density = DEFAULT_WOOD_DENSITY_OZ_IN3 * (baseline_inertials.mass_oz / tor_mass_raw)
                            else:
                                max_mass = baseline_inertials.mass_oz + 2.0
                                base_density = DEFAULT_WOOD_DENSITY_OZ_IN3
                                if tor_mass_raw > max_mass:
                                    tor_density = DEFAULT_WOOD_DENSITY_OZ_IN3 * (max_mass / tor_mass_raw)
                                else:
                                    tor_density = DEFAULT_WOOD_DENSITY_OZ_IN3

                            seed = int(4000 + cor * 100 + beta * 1000 + s_scale * 100)
                            rng_base = np.random.default_rng(seed)
                            rng_tor = np.random.default_rng(seed)
                            base_res = simulate_design(
                                params,
                                baseline_profile,
                                base_density,
                                swing_s,
                                impact_mean,
                                impact_sigma_s,
                                player,
                                args.n_sens,
                                rng_base,
                                cor=cor,
                            )
                            tor_res = simulate_design(
                                params,
                                tor_prof,
                                tor_density,
                                swing_s,
                                impact_mean,
                                impact_sigma_s,
                                player,
                                args.n_sens,
                                rng_tor,
                                cor=cor,
                            )
                            sensitivity_rows.append(
                                {
                                    "player": name,
                                    "mass_mode": mode,
                                    "cor": cor,
                                    "beta": beta,
                                    "impact_sigma_scale": s_scale,
                                    "delta_ev": tor_res["ev_mean_mph"] - base_res["ev_mean_mph"],
                                    "delta_p10": tor_res["ev_p10_mph"] - base_res["ev_p10_mph"],
                                    "delta_p90": tor_res["ev_p90_mph"] - base_res["ev_p90_mph"],
                                    "delta_hr": (tor_res.get("hr_proxy_good_la") or 0)
                                    - (base_res.get("hr_proxy_good_la") or 0),
                                }
                            )

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "torpedo_results.csv"), index=False)
    pd.DataFrame(summary).to_csv(os.path.join(out_dir, "summary.csv"), index=False)
    if bootstrap_rows:
        pd.DataFrame(bootstrap_rows).to_csv(os.path.join(out_dir, "bootstrap_deltas.csv"), index=False)
    if bootstrap_summary:
        pd.DataFrame(bootstrap_summary).to_csv(os.path.join(out_dir, "bootstrap_summary.csv"), index=False)
    if sensitivity_rows:
        pd.DataFrame(sensitivity_rows).to_csv(os.path.join(out_dir, "sensitivity_deltas.csv"), index=False)
        df_sens = pd.DataFrame(sensitivity_rows)
        for mode in ["preserve", "plus2"]:
            for player_name in players:
                dfm = df_sens[(df_sens["player"] == player_name) & (df_sens["mass_mode"] == mode)]
                if dfm.empty:
                    continue
                sensitivity_summary.append(
                    {
                        "player": player_name,
                        "mass_mode": mode,
                        "delta_ev_min": float(dfm["delta_ev"].min()),
                        "delta_ev_max": float(dfm["delta_ev"].max()),
                        "delta_p10_min": float(dfm["delta_p10"].min()),
                        "delta_p10_max": float(dfm["delta_p10"].max()),
                        "delta_p90_min": float(dfm["delta_p90"].min()),
                        "delta_p90_max": float(dfm["delta_p90"].max()),
                        "delta_hr_min": float(dfm["delta_hr"].min()),
                        "delta_hr_max": float(dfm["delta_hr"].max()),
                    }
                )
        if sensitivity_summary:
            pd.DataFrame(sensitivity_summary).to_csv(
                os.path.join(out_dir, "sensitivity_summary.csv"), index=False
            )

    print("\n=== Summary (best vs baseline) ===")
    for s in summary:
        print(
            f"{s['player']} [{s['mass_mode']}]: EV +{s['delta_ev']:.2f} mph, P10 +{s['delta_p10']:.2f} mph, "
            f"P90 +{s['delta_p90']:.2f} mph, "
            f"Contact +{s['delta_contact']*100:.2f} pp, HR proxy(top LA20%) +{s['delta_hr']*100:.2f} pp; "
            f"Best design = {s['best_design']} (impact mean {s['impact_mean']:.2f} in)"
        )

    if bootstrap_summary:
        print("\n=== Bootstrap 95% CI (torpedo vs baseline) ===")
        for s in bootstrap_summary:
            print(
                f"{s['player']} [{s['mass_mode']}]: "
                f"EV {s['delta_ev_ci_mid']:.2f} mph "
                f"[{s['delta_ev_ci_lo']:.2f}, {s['delta_ev_ci_hi']:.2f}], "
                f"P90 {s['delta_p90_ci_mid']:.2f} mph "
                f"[{s['delta_p90_ci_lo']:.2f}, {s['delta_p90_ci_hi']:.2f}], "
                f"HR proxy {s['delta_hr_ci_mid']*100:.2f} pp "
                f"[{s['delta_hr_ci_lo']*100:.2f}, {s['delta_hr_ci_hi']*100:.2f}]"
            )

    if sensitivity_summary:
        print("\n=== Sensitivity Range (torpedo vs baseline) ===")
        for s in sensitivity_summary:
            print(
                f"{s['player']} [{s['mass_mode']}]: "
                f"EV [{s['delta_ev_min']:.2f}, {s['delta_ev_max']:.2f}] mph, "
                f"P90 [{s['delta_p90_min']:.2f}, {s['delta_p90_max']:.2f}] mph, "
                f"HR proxy [{s['delta_hr_min']*100:.2f}, {s['delta_hr_max']*100:.2f}] pp"
            )


if __name__ == "__main__":
    run()
