"""Optimization loops for bat design."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple

import numpy as np

from .evaluate import EvalConfig, evaluate_design, score_design
from .geometry import BatParams
from .params import ParamSpec, clamp_vector, random_vector, vector_to_params
from .swing import SwingModel


@dataclass
class OptimizationConfig:
    alpha: float
    iterations: int
    popsize: int
    elite_frac: float
    seed: int
    sigma_scale: float
    min_sigma: float


@dataclass
class OptimizationResult:
    best_params: BatParams
    best_score: float
    history: List[Dict[str, object]]


def optimize_cem(
    specs: List[ParamSpec],
    eval_cfg: EvalConfig,
    swing: SwingModel,
    opt_cfg: OptimizationConfig,
    initial: List[float] | None = None,
    constraint_fn: Callable[[BatParams], bool] | None = None,
    log_fn: Callable[[Dict[str, object]], None] | None = None,
    eval_kwargs: Dict[str, object] | None = None,
) -> OptimizationResult:
    rng = np.random.default_rng(opt_cfg.seed)

    low = np.array([s.low for s in specs])
    high = np.array([s.high for s in specs])
    eval_kwargs = {} if eval_kwargs is None else eval_kwargs

    if initial is None:
        mean = np.array(random_vector(rng, specs))
    else:
        mean = np.array(clamp_vector(initial, specs))

    sigma = (high - low) * opt_cfg.sigma_scale
    sigma = np.maximum(sigma, opt_cfg.min_sigma)

    history = []
    best_score = -1e9
    best_params = None

    for it in range(opt_cfg.iterations):
        population = []
        scores = []
        results = []

        for _ in range(opt_cfg.popsize):
            vec = rng.normal(mean, sigma)
            vec = np.array(clamp_vector(vec.tolist(), specs))
            params = vector_to_params(vec.tolist(), specs)
            if constraint_fn and not constraint_fn(params):
                scores.append(-1e9)
                results.append({"ok": False, "reason": "constraint_fn"})
                if log_fn:
                    log_fn({"params": params, "ok": False, "reason": "constraint_fn"})
                population.append(vec)
                continue

            res = evaluate_design(params, swing, eval_cfg, rng, **eval_kwargs)
            if not res["ok"]:
                scores.append(-1e9)
                results.append(res)
                if log_fn:
                    log_fn({"params": params, "ok": False, "reason": res.get("reason", "invalid")})
                population.append(vec)
                continue

            score = score_design(res["ev_mean_mph"], res["ev_p10_mph"], opt_cfg.alpha)
            if log_fn:
                log_fn(
                    {
                        "params": params,
                        "inertials": res["inertials"],
                        "v_bat_mph": res["v_bat_mph"],
                        "ev_mean_mph": res["ev_mean_mph"],
                        "ev_p10_mph": res["ev_p10_mph"],
                        "ev_p50_mph": res["ev_p50_mph"],
                        "sting_proxy_mean": res["sting_proxy_mean"],
                        "score": score,
                        "ok": True,
                    }
                )
            scores.append(score)
            results.append(res)
            population.append(vec)

        scores_arr = np.array(scores)
        elite_count = max(2, int(opt_cfg.elite_frac * opt_cfg.popsize))
        elite_idx = np.argsort(scores_arr)[-elite_count:]
        elite = np.array([population[i] for i in elite_idx])

        mean = elite.mean(axis=0)
        sigma = elite.std(axis=0)
        sigma = np.maximum(sigma, opt_cfg.min_sigma)

        iter_best_idx = int(np.argmax(scores_arr))
        iter_best_score = float(scores_arr[iter_best_idx])
        iter_best_res = results[iter_best_idx]

        if iter_best_score > best_score and iter_best_res.get("ok"):
            best_score = iter_best_score
            best_params = iter_best_res["params"]

        history.append(
            {
                "iteration": it,
                "best_score": iter_best_score,
                "mean": mean.tolist(),
                "sigma": sigma.tolist(),
            }
        )

    if best_params is None:
        raise RuntimeError("Optimization failed to find a valid design")

    return OptimizationResult(best_params=best_params, best_score=best_score, history=history)
