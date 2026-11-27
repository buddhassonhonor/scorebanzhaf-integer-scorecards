"""
Subset-sum Banzhaf attribution harness for fixed integer scorecards.

Compares exhaustive per-feature coalition counting against exact subset-sum
dynamic programming for threshold-scorecard Banzhaf pivotal counts.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import random
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ScorecardConfig:
    n_features: int
    min_weight: int
    max_weight: int
    threshold_fraction: float


def config_for_mode(mode: str) -> ScorecardConfig:
    if mode == "quick":
        return ScorecardConfig(n_features=18, min_weight=1, max_weight=11, threshold_fraction=0.52)
    return ScorecardConfig(n_features=20, min_weight=1, max_weight=12, threshold_fraction=0.51)


def generate_scorecard(seed: int, cfg: ScorecardConfig) -> tuple[list[int], int]:
    rng = random.Random(944_100 + seed)
    weights: list[int] = []
    for feature in range(cfg.n_features):
        base = cfg.min_weight + ((feature * 5 + seed * 3) % (cfg.max_weight - cfg.min_weight + 1))
        if feature % 6 == 0:
            base += 3
        if feature % 10 == 3:
            base += 2
        jitter = rng.choice([-1, 0, 0, 1])
        weights.append(max(cfg.min_weight, min(cfg.max_weight + 3, base + jitter)))
    threshold = int(round(sum(weights) * cfg.threshold_fraction))
    threshold = max(min(weights) + 1, min(sum(weights) - 1, threshold))
    return weights, threshold


def all_subset_scores(weights: list[int]) -> list[int]:
    scores = [0]
    for weight in weights:
        scores += [score + weight for score in scores]
    return scores


def exhaustive_banzhaf(weights: list[int], threshold: int) -> tuple[list[int], int]:
    n_features = len(weights)
    subset_scores = all_subset_scores(weights)
    pivotal_counts = [0 for _ in weights]
    operations = 0
    for feature, weight in enumerate(weights):
        bit = 1 << feature
        pivotal = 0
        lower = threshold - weight
        upper = threshold - 1
        for mask, score in enumerate(subset_scores):
            if mask & bit:
                continue
            operations += 1
            if lower <= score <= upper:
                pivotal += 1
        pivotal_counts[feature] = pivotal
    return pivotal_counts, operations


def subset_sum_distribution_excluding(weights: list[int], omit_feature: int) -> tuple[dict[int, int], int]:
    dist: dict[int, int] = {0: 1}
    operations = 0
    for feature, weight in enumerate(weights):
        if feature == omit_feature:
            continue
        updated: defaultdict[int, int] = defaultdict(int)
        for score, count in dist.items():
            updated[score] += count
            updated[score + weight] += count
            operations += 1
        dist = dict(updated)
    return dist, operations


def dp_banzhaf(weights: list[int], threshold: int) -> tuple[list[int], int]:
    pivotal_counts = [0 for _ in weights]
    operations = 0
    for feature, weight in enumerate(weights):
        dist, dist_ops = subset_sum_distribution_excluding(weights, feature)
        operations += dist_ops
        lower = threshold - weight
        upper = threshold - 1
        pivotal_counts[feature] = sum(count for score, count in dist.items() if lower <= score <= upper)
        operations += max(0, upper - lower + 1)
    return pivotal_counts, operations


def normalized(values: list[int], n_features: int) -> list[float]:
    denom = float(1 << (n_features - 1))
    return [value / denom for value in values]


def rank_signature(values: list[int]) -> list[int]:
    return sorted(range(len(values)), key=lambda idx: (-values[idx], idx))


def run_experiment(seed: int, mode: str) -> dict[str, object]:
    cfg = config_for_mode(mode)
    start = time.perf_counter()
    weights, threshold = generate_scorecard(seed, cfg)
    baseline_counts, baseline_ops = exhaustive_banzhaf(weights, threshold)
    treatment_counts, treatment_ops = dp_banzhaf(weights, threshold)
    runtime_sec = time.perf_counter() - start

    baseline_values = normalized(baseline_counts, cfg.n_features)
    treatment_values = normalized(treatment_counts, cfg.n_features)
    max_count_diff = max(abs(a - b) for a, b in zip(baseline_counts, treatment_counts))
    max_value_diff = max(abs(a - b) for a, b in zip(baseline_values, treatment_values))
    baseline_rank = rank_signature(baseline_counts)
    treatment_rank = rank_signature(treatment_counts)
    reduction = (baseline_ops - treatment_ops) / baseline_ops if baseline_ops else 0.0

    return {
        "seed": seed,
        "mode": mode,
        "config": cfg.__dict__,
        "weights": weights,
        "threshold": threshold,
        "baseline_operation_proxy": baseline_ops,
        "treatment_operation_proxy": treatment_ops,
        "banzhaf_attribution_work_reduction_ratio": reduction,
        "baseline_pivotal_counts": baseline_counts,
        "treatment_pivotal_counts": treatment_counts,
        "baseline_banzhaf_values": baseline_values,
        "treatment_banzhaf_values": treatment_values,
        "max_pivotal_count_abs_diff": float(max_count_diff),
        "max_banzhaf_value_abs_diff": float(max_value_diff),
        "baseline_top_feature": int(baseline_rank[0]),
        "treatment_top_feature": int(treatment_rank[0]),
        "top_feature_match": 1.0 if baseline_rank[0] == treatment_rank[0] else 0.0,
        "rank_signature_match": 1.0 if baseline_rank == treatment_rank else 0.0,
        "rank_signature": baseline_rank,
        "runtime_sec": runtime_sec,
    }


def emit_metric(path: Path, row: dict[str, object]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")


def write_attribution_csv(path: Path, result: dict[str, object]) -> None:
    weights = result["weights"]  # type: ignore[assignment]
    baseline_counts = result["baseline_pivotal_counts"]  # type: ignore[assignment]
    treatment_counts = result["treatment_pivotal_counts"]  # type: ignore[assignment]
    baseline_values = result["baseline_banzhaf_values"]  # type: ignore[assignment]
    treatment_values = result["treatment_banzhaf_values"]  # type: ignore[assignment]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "feature",
                "weight",
                "baseline_pivotal_count",
                "treatment_pivotal_count",
                "baseline_banzhaf_value",
                "treatment_banzhaf_value",
            ],
        )
        writer.writeheader()
        for feature in range(len(weights)):  # type: ignore[arg-type]
            writer.writerow(
                {
                    "feature": feature,
                    "weight": weights[feature],
                    "baseline_pivotal_count": baseline_counts[feature],
                    "treatment_pivotal_count": treatment_counts[feature],
                    "baseline_banzhaf_value": f"{baseline_values[feature]:.12g}",
                    "treatment_banzhaf_value": f"{treatment_values[feature]:.12g}",
                }
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--mode", choices=["quick", "expanded"], required=True)
    parser.add_argument("--config", default="")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    artifacts_dir = run_dir / "artifacts"
    plots_dir = run_dir / "plots"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    result = run_experiment(args.seed, args.mode)
    seed = args.seed
    mode = args.mode
    common = {"seed": seed, "mode": mode}

    metrics_path = run_dir / "metrics.jsonl"
    primary = float(result["banzhaf_attribution_work_reduction_ratio"])
    baseline_ops = float(result["baseline_operation_proxy"])
    treatment_ops = float(result["treatment_operation_proxy"])
    max_count_diff = float(result["max_pivotal_count_abs_diff"])
    max_value_diff = float(result["max_banzhaf_value_abs_diff"])
    top_match = float(result["top_feature_match"])
    rank_match = float(result["rank_signature_match"])
    runtime_sec = float(result["runtime_sec"])

    emit_metric(
        metrics_path,
        {
            **common,
            "metric_name": "banzhaf_attribution_work_reduction_ratio",
            "metric_value": primary,
            "baseline": baseline_ops,
            "treatment": treatment_ops,
            "primary": True,
        },
    )
    emit_metric(
        metrics_path,
        {
            **common,
            "metric_name": "max_pivotal_count_abs_diff",
            "metric_value": max_count_diff,
            "baseline": 0.0,
            "treatment": max_count_diff,
            "primary": False,
        },
    )
    emit_metric(
        metrics_path,
        {
            **common,
            "metric_name": "max_banzhaf_value_abs_diff",
            "metric_value": max_value_diff,
            "baseline": 0.0,
            "treatment": max_value_diff,
            "primary": False,
        },
    )
    emit_metric(
        metrics_path,
        {
            **common,
            "metric_name": "top_feature_match",
            "metric_value": top_match,
            "baseline": 1.0,
            "treatment": top_match,
            "primary": False,
        },
    )
    emit_metric(
        metrics_path,
        {
            **common,
            "metric_name": "rank_signature_match",
            "metric_value": rank_match,
            "baseline": 1.0,
            "treatment": rank_match,
            "primary": False,
        },
    )
    emit_metric(
        metrics_path,
        {
            **common,
            "metric_name": "guardrail_work_reduction_ratio",
            "metric_value": primary,
            "guardrail": True,
            "guardrail_min": 0.90,
            "guardrail_pass": primary >= 0.90,
            "primary": False,
        },
    )
    emit_metric(
        metrics_path,
        {
            **common,
            "metric_name": "guardrail_pivotal_count_exactness",
            "metric_value": max_count_diff,
            "guardrail": True,
            "guardrail_max": 0.0,
            "guardrail_pass": max_count_diff <= 0.0,
            "primary": False,
        },
    )
    emit_metric(
        metrics_path,
        {
            **common,
            "metric_name": "guardrail_banzhaf_value_exactness",
            "metric_value": max_value_diff,
            "guardrail": True,
            "guardrail_max": 0.0,
            "guardrail_pass": max_value_diff <= 0.0,
            "primary": False,
        },
    )
    emit_metric(
        metrics_path,
        {
            **common,
            "metric_name": "guardrail_top_feature_match",
            "metric_value": top_match,
            "guardrail": True,
            "guardrail_min": 1.0,
            "guardrail_pass": top_match >= 1.0,
            "primary": False,
        },
    )
    emit_metric(
        metrics_path,
        {
            **common,
            "metric_name": "guardrail_rank_signature_match",
            "metric_value": rank_match,
            "guardrail": True,
            "guardrail_min": 1.0,
            "guardrail_pass": rank_match >= 1.0,
            "primary": False,
        },
    )
    emit_metric(
        metrics_path,
        {
            **common,
            "metric_name": "guardrail_runtime_sec",
            "metric_value": runtime_sec,
            "guardrail": True,
            "guardrail_max": 20.0,
            "guardrail_pass": runtime_sec <= 20.0,
            "primary": False,
        },
    )

    (artifacts_dir / f"subset_sum_banzhaf_scorecard_attribution_seed_{seed}.json").write_text(
        json.dumps(result, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    write_attribution_csv(
        artifacts_dir / f"subset_sum_banzhaf_scorecard_attribution_seed_{seed}.csv",
        result,
    )
    (artifacts_dir / f"subset_sum_banzhaf_repro_seed_{seed}.json").write_text(
        json.dumps(
            {
                "python": sys.executable,
                "python_version": sys.version,
                "platform": platform.platform(),
                "seed": seed,
                "mode": mode,
                "config_path": args.config,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    print(
        "subset-sum Banzhaf scorecard attribution completed "
        f"seed={seed} mode={mode} reduction={primary:.6f} "
        f"max_count_diff={max_count_diff:.6g} runtime={runtime_sec:.4f}s"
    )


if __name__ == "__main__":
    main()
