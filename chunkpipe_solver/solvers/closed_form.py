from __future__ import annotations

from typing import Any

from ..domain import SolveResult, WorkloadProblem
from ..errors import SolverError
from .base import BoundarySolver


class ClosedFormSolver(BoundarySolver):
    name = "closed_form"

    def solve(self, problem: WorkloadProblem, options: dict[str, Any]) -> SolveResult:
        problem.validate()
        if problem.constraints.alignment != 1:
            raise SolverError("closed_form is a continuous relaxation and requires alignment: 1")
        if problem.recompute is not None:
            raise SolverError(
                "closed_form does not support activation recomputation (chunks are no longer "
                "homogeneous); use grid_threshold or minimax_dp"
            )
        first = problem.stages[0]
        if first.routing != 0 or any(
            (stage.fixed, stage.linear, stage.pair, stage.routing)
            != (first.fixed, first.linear, first.pair, first.routing)
            for stage in problem.stages[1:]
        ):
            raise SolverError("closed form requires homogeneous stages and zero routing term")
        c = problem.constraints
        total_potential = first.potential(c.sequence_length)
        if total_potential == 0:
            boundaries = [
                c.sequence_length * index / c.chunk_count
                for index in range(c.chunk_count + 1)
            ]
        else:
            boundaries = [0.0]
            for index in range(1, c.chunk_count):
                boundaries.append(first.inverse_potential(total_potential * index / c.chunk_count))
            boundaries.append(float(c.sequence_length))
        lengths = [right - left for left, right in zip(boundaries, boundaries[1:])]
        tolerance = float(options.get("constraint_tolerance", 1e-7))
        if min(lengths) < c.min_chunk_tokens - tolerance or max(lengths) > c.max_chunk_tokens + tolerance:
            raise SolverError("closed-form boundaries violate configured length constraints")
        objective = max(problem.edge_cost(left, right) for left, right in zip(boundaries, boundaries[1:]))
        return SolveResult(
            boundaries=tuple(boundaries),
            objective=objective,
            solver=self.name,
            exact_on_domain=False,
            metadata={"potential_increment": total_potential / c.chunk_count},
        )
