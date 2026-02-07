"""Fallback / fast path search strategies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from .archetypes import generate_archetypes
from .evaluate import EvalConfig, evaluate_design, score_design
from .geometry import BatParams, build_profile
from .inertial import compute_inertials
from .params import ParamSpec, random_vector, vector_to_params
from .swing import SwingModel


@dataclass
class MoiFirstConfig:
    moi_min: float
    moi_max: float
    samples: int
    alpha: float


def moi_first_search(
    specs: List[ParamSpec],
    eval_cfg: EvalConfig,
    swing: SwingModel,
    cfg: MoiFirstConfig,
    seed: int,
) -> Dict[str, object]:
    rng = np.random.default_rng(seed)

    best_score = -1e9
    best_result = None
    kept = 0

    for _ in range(cfg.samples):
        vec = random_vector(rng, specs)
        params = vector_to_params(vec, specs)
        profile = build_profile(params)
        inertials = compute_inertials(params, profile, eval_cfg.density_oz_in3, eval_cfg.pivot_in)
        if not (cfg.moi_min <= inertials.moi_about_pivot_oz_in2 <= cfg.moi_max):
            continue

        res = evaluate_design(params, swing, eval_cfg, rng)
        if not res["ok"]:
            continue

        kept += 1
        score = score_design(res["ev_mean_mph"], res["ev_p10_mph"], cfg.alpha)
        if score > best_score:
            best_score = score
            best_result = res

    return {
        "best_score": best_score,
        "best_result": best_result,
        "kept": kept,
    }


def archetype_sweep(
    eval_cfg: EvalConfig,
    swing: SwingModel,
    alpha: float,
    seed: int,
) -> Dict[str, object]:
    rng = np.random.default_rng(seed)
    archetypes = generate_archetypes()

    results = []
    for name, params in archetypes.items():
        res = evaluate_design(params, swing, eval_cfg, rng)
        if not res["ok"]:
            continue
        score = score_design(res["ev_mean_mph"], res["ev_p10_mph"], alpha)
        results.append({"name": name, "score": score, "result": res})

    results.sort(key=lambda x: x["score"], reverse=True)
    return {"ranked": results}
