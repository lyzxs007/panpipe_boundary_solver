from __future__ import annotations

from typing import Any, Callable

from .domain import WorkloadProblem
from .errors import ConfigError
from .solvers import (
    BoundarySolver,
    ClosedFormSolver,
    ContinuousThresholdSolver,
    GridThresholdSolver,
    MinimaxDPSolver,
)

SolverFactory = Callable[[], BoundarySolver]

_REGISTRY: dict[str, SolverFactory] = {}


def register_solver(name: str, factory: SolverFactory) -> None:
    if not name:
        raise ValueError("solver name cannot be empty")
    _REGISTRY[name] = factory


def create_solver(name: str, problem: WorkloadProblem, options: dict[str, Any]) -> BoundarySolver:
    if name == "auto":
        # Chunk boundaries are integer token indices for every alignment,
        # including alignment=1. Continuous and closed-form solvers remain
        # available explicitly as relaxation tools.
        name = "grid_threshold"
    try:
        return _REGISTRY[name]()
    except KeyError as error:
        choices = ", ".join(sorted(_REGISTRY))
        raise ConfigError(f"unknown solver {name!r}; available: {choices}, auto") from error


def _closed_form_applicable(problem: WorkloadProblem) -> bool:
    first = problem.stages[0]
    c = problem.constraints
    if first.routing != 0 or c.alignment != 1:
        return False
    homogeneous = all(
        stage.fixed == first.fixed
        and stage.linear == first.linear
        and stage.pair == first.pair
        and stage.routing == 0
        for stage in problem.stages
    )
    if not homogeneous:
        return False
    total = first.potential(c.sequence_length)
    if total == 0:
        boundaries = [
            c.sequence_length * index / c.chunk_count
            for index in range(c.chunk_count + 1)
        ]
    else:
        boundaries = [
            first.inverse_potential(total * index / c.chunk_count)
            for index in range(c.chunk_count + 1)
        ]
    lengths = [right - left for left, right in zip(boundaries, boundaries[1:])]
    return min(lengths) >= c.min_chunk_tokens and max(lengths) <= c.max_chunk_tokens


register_solver("closed_form", ClosedFormSolver)
register_solver("continuous_threshold", ContinuousThresholdSolver)
register_solver("grid_threshold", GridThresholdSolver)
register_solver("minimax_dp", MinimaxDPSolver)
