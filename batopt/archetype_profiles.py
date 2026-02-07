"""Swing + design archetypes for player-type analysis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass
class ArchetypeProfile:
    name: str
    description: str
    # Design constraints
    mass_range: Tuple[float, float]
    length_range: Tuple[float, float]
    barrel_len_range: Tuple[float, float]
    taper_len_range: Tuple[float, float]
    handle_radius_range: Tuple[float, float]
    barrel_radius_range: Tuple[float, float]
    cup_range: Tuple[float, float]
    # Swing profile
    v_ref_mph: float
    bat_speed_std_mph: float
    impact_mean_from_barrel_end_in: float
    impact_sigma_in: float
    offcenter_sigma_in: float
    attack_angle_mean_deg: float
    attack_angle_std_deg: float
    swing_plane_std_deg: float
    pitch_approach_angle_deg: float


def get_archetype_profiles() -> List[ArchetypeProfile]:
    return [
        ArchetypeProfile(
            name="power_endloaded",
            description="High bat speed, larger barrel, slightly more timing/off-center variance.",
            mass_range=(31.0, 33.5),
            length_range=(33.0, 34.0),
            barrel_len_range=(12.5, 14.0),
            taper_len_range=(6.5, 9.5),
            handle_radius_range=(0.45, 0.53),
            barrel_radius_range=(1.23, 1.305),
            cup_range=(0.0, 0.4),
            v_ref_mph=72.0,
            bat_speed_std_mph=2.0,
            impact_mean_from_barrel_end_in=5.0,
            impact_sigma_in=1.8,
            offcenter_sigma_in=0.45,
            attack_angle_mean_deg=12.0,
            attack_angle_std_deg=4.0,
            swing_plane_std_deg=3.0,
            pitch_approach_angle_deg=-5.0,
        ),
        ArchetypeProfile(
            name="balanced_allaround",
            description="Moderate bat speed, balanced profiles, moderate variance.",
            mass_range=(30.0, 32.5),
            length_range=(33.0, 34.0),
            barrel_len_range=(11.5, 13.0),
            taper_len_range=(8.0, 11.0),
            handle_radius_range=(0.50, 0.57),
            barrel_radius_range=(1.20, 1.28),
            cup_range=(0.3, 0.9),
            v_ref_mph=70.0,
            bat_speed_std_mph=1.5,
            impact_mean_from_barrel_end_in=5.0,
            impact_sigma_in=1.3,
            offcenter_sigma_in=0.35,
            attack_angle_mean_deg=8.0,
            attack_angle_std_deg=3.0,
            swing_plane_std_deg=2.5,
            pitch_approach_angle_deg=-5.0,
        ),
        ArchetypeProfile(
            name="contact_control",
            description="Lower bat speed, thicker handle, high contact consistency.",
            mass_range=(29.0, 31.5),
            length_range=(32.5, 33.5),
            barrel_len_range=(11.0, 12.5),
            taper_len_range=(9.0, 12.0),
            handle_radius_range=(0.55, 0.60),
            barrel_radius_range=(1.18, 1.25),
            cup_range=(0.4, 1.0),
            v_ref_mph=68.0,
            bat_speed_std_mph=1.2,
            impact_mean_from_barrel_end_in=5.0,
            impact_sigma_in=0.9,
            offcenter_sigma_in=0.25,
            attack_angle_mean_deg=5.0,
            attack_angle_std_deg=2.0,
            swing_plane_std_deg=2.0,
            pitch_approach_angle_deg=-5.0,
        ),
    ]
