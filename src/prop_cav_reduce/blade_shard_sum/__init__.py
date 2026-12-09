"""Centered two-pass parallel moment merge and normal-equation shard reduction."""

from .contracts import NormalEquationSolution, ShardMoments
from .service import (
    merge_shard_moments,
    predict_kt,
    solve_normal_equations,
    summarize_shard,
)

__all__ = [
    "NormalEquationSolution",
    "ShardMoments",
    "merge_shard_moments",
    "predict_kt",
    "solve_normal_equations",
    "summarize_shard",
]
