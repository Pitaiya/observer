#!/usr/bin/env python3
"""Canonical Isolation Forest reference oracle (Liu, Ting & Zhou, 2008).

Dev/CI-only script using Python standard library only (no third-party deps).
Never shipped in the Go binary.

Usage:
    python3 scripts/iforest_oracle.py --verify
    python3 scripts/iforest_oracle.py --output /tmp/iforest_fixture.json
    python3 scripts/iforest_oracle.py --verify --output /tmp/iforest_fixture.json
"""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

EULER_GAMMA = 0.5772156649015329
NUM_FEATURES = 4
REFERENCE_N_VALUES = (0, 1, 2, 10, 64, 128, 256, 512)


@dataclass
class IsolationNode:
    size: int
    is_leaf: bool = False
    split_feature: int = 0
    split_value: float = 0.0
    left: Optional["IsolationNode"] = None
    right: Optional["IsolationNode"] = None


def expected_path_length(n: int) -> float:
    """Compute c(n), the average unsuccessful search path length in a BST."""
    if n <= 1:
        return 0.0
    if n == 2:
        return 1.0
    nf = float(n)
    harmonic = math.log(nf - 1.0) + EULER_GAMMA
    return 2.0 * (harmonic - (nf - 1.0) / nf)


def max_tree_depth(subsample_size: int) -> int:
    """Return ceil(log2(psi)), the canonical Isolation Tree height limit."""
    if subsample_size <= 1:
        return 0
    return int(math.ceil(math.log2(float(subsample_size))))


def anomaly_score(avg_path: float, norm_factor: float) -> float:
    """Map average path length E(h(x)) and c(n) into [0, 1]."""
    if norm_factor == 0.0:
        return 0.5
    score = 2.0 ** (-avg_path / norm_factor)
    if score < 0.0:
        return 0.0
    if score > 1.0:
        return 1.0
    return score


def build_isolation_tree(
    points: Sequence[Sequence[float]],
    depth: int,
    max_depth: int,
    rng: random.Random,
) -> IsolationNode:
    """Recursively build a single Isolation Tree node."""
    n = len(points)
    if n <= 1 or depth >= max_depth:
        return IsolationNode(size=n, is_leaf=True)

    num_features = len(points[0])
    min_vals = list(points[0])
    max_vals = list(points[0])
    for pt in points[1:]:
        for f in range(num_features):
            val = pt[f]
            if val < min_vals[f]:
                min_vals[f] = val
            if val > max_vals[f]:
                max_vals[f] = val

    variable_features = [f for f in range(num_features) if min_vals[f] < max_vals[f]]
    if not variable_features:
        return IsolationNode(size=n, is_leaf=True)

    split_feature = rng.choice(variable_features)
    low = min_vals[split_feature]
    high = max_vals[split_feature]
    split_value = low + rng.random() * (high - low)

    left = [pt for pt in points if pt[split_feature] < split_value]
    right = [pt for pt in points if pt[split_feature] >= split_value]

    if not left or not right:
        return IsolationNode(size=n, is_leaf=True)

    return IsolationNode(
        size=n,
        is_leaf=False,
        split_feature=split_feature,
        split_value=split_value,
        left=build_isolation_tree(left, depth + 1, max_depth, rng),
        right=build_isolation_tree(right, depth + 1, max_depth, rng),
    )


def path_length(node: Optional[IsolationNode], point: Sequence[float], depth: int = 0) -> float:
    """Compute h(x) for point traversing node starting at depth."""
    if node is None:
        return float(depth)
    if node.is_leaf:
        return float(depth) + expected_path_length(node.size)
    if point[node.split_feature] < node.split_value:
        return path_length(node.left, point, depth + 1)
    return path_length(node.right, point, depth + 1)


class IsolationForest:
    """Canonical pure-stdlib Isolation Forest reference implementation."""

    def __init__(
        self,
        num_trees: int = 100,
        subsample_size: int = 256,
        seed: int = 42,
    ) -> None:
        if num_trees <= 0:
            raise ValueError("num_trees must be > 0")
        if subsample_size <= 0:
            raise ValueError("subsample_size must be > 0")
        self.num_trees = num_trees
        self.subsample_size = subsample_size
        self.seed = seed
        self.trees: List[IsolationNode] = []
        self.norm_factor: float = 0.0
        self.max_depth: int = 0

    def fit(self, data: Sequence[Sequence[float]]) -> "IsolationForest":
        """Train the ensemble on data using random subsamples without replacement."""
        if not data:
            raise ValueError("training data must be non-empty")
        for idx, pt in enumerate(data):
            if len(pt) != NUM_FEATURES:
                raise ValueError(f"data[{idx}] must have {NUM_FEATURES} features")
            for f, val in enumerate(pt):
                if not math.isfinite(val):
                    raise ValueError(f"data[{idx}][{f}] must be finite")

        effective_subsample = min(self.subsample_size, len(data))
        self.max_depth = max_tree_depth(effective_subsample)
        self.norm_factor = expected_path_length(effective_subsample)

        rng = random.Random(self.seed)
        self.trees = []
        for _ in range(self.num_trees):
            sample = rng.sample(list(data), effective_subsample)
            tree = build_isolation_tree(sample, 0, self.max_depth, rng)
            self.trees.append(tree)
        return self

    def score(self, point: Sequence[float]) -> float:
        """Compute normalized anomaly score s(x, n) in [0, 1]."""
        if not self.trees:
            raise RuntimeError("IsolationForest must be fitted before scoring")
        if len(point) != NUM_FEATURES:
            raise ValueError(f"point must have {NUM_FEATURES} features")
        for f, val in enumerate(point):
            if not math.isfinite(val):
                raise ValueError(f"point[{f}] must be finite")

        total = sum(path_length(tree, point, 0) for tree in self.trees)
        avg = total / float(len(self.trees))
        return anomaly_score(avg, self.norm_factor)


def _lcg_next(state: int) -> Tuple[int, float]:
    """Deterministic 64-bit LCG returning (next_state, float in [0, 1))."""
    next_state = (state * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
    unit = (next_state >> 11) / float(1 << 53)
    return next_state, unit


def _lcg_normal(state: int) -> Tuple[int, float]:
    """Approximate standard normal via Irwin-Hall (sum of 12 uniforms - 6)."""
    total = 0.0
    for _ in range(12):
        state, u = _lcg_next(state)
        total += u
    return state, total - 6.0


def generate_parity_dataset(
    num_normal: int = 256,
    num_outliers: int = 24,
) -> Tuple[List[List[float]], List[List[float]]]:
    """Generate the shared deterministic synthetic dataset.

    Features are [latency_ms, error_rate, request_rate, pod_health].
    Matches internal/detector/adapters/iforest/parity_test.go exactly.
    """
    state = 0x5EED123456789ABC

    normal: List[List[float]] = []
    for _ in range(num_normal):
        state, z0 = _lcg_normal(state)
        state, z1 = _lcg_normal(state)
        state, z2 = _lcg_normal(state)
        state, z3 = _lcg_normal(state)
        latency = max(5.0, 20.0 + z0 * 2.0)
        error_rate = min(1.0, max(0.0, 0.01 + abs(z1) * 0.002))
        request_rate = max(10.0, 500.0 + z2 * 15.0)
        pod_health = min(1.0, max(0.5, 0.96 + z3 * 0.015))
        normal.append([latency, error_rate, request_rate, pod_health])

    outliers: List[List[float]] = []
    for i in range(num_outliers):
        state, u0 = _lcg_next(state)
        state, u1 = _lcg_next(state)
        kind = i % 3
        if kind == 0:
            # Latency spike with cascading slowdown and errors
            outliers.append([450.0 + u0 * 250.0, 0.25 + u1 * 0.15, 80.0, 0.35 + u0 * 0.15])
        elif kind == 1:
            # Severe HTTP error burst with degraded latency/health
            outliers.append([180.0 + u0 * 80.0, 0.65 + u1 * 0.30, 120.0, 0.25 + u1 * 0.15])
        else:
            # Pod health collapse + elevated latency and errors
            outliers.append([320.0 + u0 * 120.0, 0.40 + u1 * 0.25, 50.0, 0.10 + u0 * 0.15])

    return normal, outliers


def roc_auc(normal_scores: Sequence[float], outlier_scores: Sequence[float]) -> float:
    """Compute ROC-AUC using the exact pairwise Mann-Whitney U statistic."""
    if not normal_scores or not outlier_scores:
        return 0.0
    wins = 0.0
    for o in outlier_scores:
        for n in normal_scores:
            if o > n:
                wins += 1.0
            elif o == n:
                wins += 0.5
    return wins / float(len(normal_scores) * len(outlier_scores))


def build_fixture(num_trees: int = 100, subsample_size: int = 256, seed: int = 42) -> dict:
    """Compute reference c(n) values, scores, and summary statistics."""
    normal, outliers = generate_parity_dataset()
    forest = IsolationForest(num_trees=num_trees, subsample_size=subsample_size, seed=seed)
    forest.fit(normal)

    normal_scores = [forest.score(pt) for pt in normal]
    outlier_scores = [forest.score(pt) for pt in outliers]

    mean_normal = sum(normal_scores) / float(len(normal_scores))
    mean_outlier = sum(outlier_scores) / float(len(outlier_scores))
    separation_gap = mean_outlier - mean_normal
    auc = roc_auc(normal_scores, outlier_scores)

    c_values = {str(n): expected_path_length(n) for n in REFERENCE_N_VALUES}

    return {
        "c_values": c_values,
        "normal_scores": normal_scores,
        "outlier_scores": outlier_scores,
        "mean_normal": mean_normal,
        "mean_outlier": mean_outlier,
        "separation_gap": separation_gap,
        "auc": auc,
    }


def verify_fixture(fixture: dict) -> None:
    """Assert mathematical invariants and outlier separation."""
    expected_refs = {
        "0": 0.0,
        "1": 0.0,
        "2": 1.0,
        "10": 2.0 * (math.log(9.0) + EULER_GAMMA - 9.0 / 10.0),
        "64": 2.0 * (math.log(63.0) + EULER_GAMMA - 63.0 / 64.0),
        "128": 2.0 * (math.log(127.0) + EULER_GAMMA - 127.0 / 128.0),
        "256": 2.0 * (math.log(255.0) + EULER_GAMMA - 255.0 / 256.0),
        "512": 2.0 * (math.log(511.0) + EULER_GAMMA - 511.0 / 512.0),
    }
    for key, ref in expected_refs.items():
        actual = fixture["c_values"][key]
        if abs(actual - ref) > 1e-12:
            raise AssertionError(f"c({key}) mismatch: got {actual}, want {ref}")

    all_scores = fixture["normal_scores"] + fixture["outlier_scores"]
    for idx, score in enumerate(all_scores):
        if not (0.0 <= score <= 1.0):
            raise AssertionError(f"score[{idx}] out of [0, 1]: {score}")

    if fixture["mean_normal"] >= 0.55:
        raise AssertionError(f"mean_normal too high: {fixture['mean_normal']:.6f}")
    if fixture["mean_outlier"] <= 0.65:
        raise AssertionError(f"mean_outlier too low: {fixture['mean_outlier']:.6f}")
    if fixture["separation_gap"] <= 0.15:
        raise AssertionError(f"separation_gap too small: {fixture['separation_gap']:.6f}")
    if fixture["auc"] < 0.95:
        raise AssertionError(f"auc too low: {fixture['auc']:.6f}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Canonical Isolation Forest Python oracle (stdlib-only)."
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify c(n) values, score bounds, and normal/outlier separation.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="",
        help="Write parity fixture JSON to this path.",
    )
    args = parser.parse_args()

    fixture = build_fixture()

    if args.verify:
        verify_fixture(fixture)
        print(
            "OK: mean_normal={mean_normal:.4f} mean_outlier={mean_outlier:.4f} "
            "gap={separation_gap:.4f} auc={auc:.4f}".format(**fixture)
        )

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(fixture, f, indent=2)
        print(f"Wrote fixture to {args.output}")

    if not args.verify and not args.output:
        parser.print_help()
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
