from __future__ import annotations

import math
from typing import Any

from ..domain import SolveResult, WorkloadProblem
from ..errors import SolverError
from .base import BoundarySolver


class MinimaxDPSolver(BoundarySolver):
    name = "minimax_dp"

    def solve(self, problem: WorkloadProblem, options: dict[str, Any]) -> SolveResult:
        problem.validate()
        c = problem.constraints
        a = c.alignment
        total = c.sequence_length // a
        q_min = math.ceil(c.min_chunk_tokens / a)
        q_max = math.floor(c.max_chunk_tokens / a)
        max_states = int(options.get("max_grid_states", 200000))
        transitions = 0
        for used in range(1, c.chunk_count + 1):
            min_end = max(used * q_min, total - (c.chunk_count - used) * q_max)
            max_end = min(used * q_max, total - (c.chunk_count - used) * q_min)
            for end in range(min_end, max_end + 1):
                low = max((used - 1) * q_min, end - q_max)
                high = min((used - 1) * q_max, end - q_min)
                transitions += max(0, high - low + 1)
        if transitions > max_states:
            raise SolverError(
                f"DP transition budget exceeded: {transitions} > {max_states}; use grid_threshold"
            )
        previous = {0: 0.0}
        parents: list[dict[int, int]] = [{} for _ in range(c.chunk_count + 1)]
        for used in range(1, c.chunk_count + 1):
            current: dict[int, float] = {}
            min_end = max(used * q_min, total - (c.chunk_count - used) * q_max)
            max_end = min(used * q_max, total - (c.chunk_count - used) * q_min)
            for start, previous_cost in previous.items():
                low = max(min_end, start + q_min)
                high = min(max_end, start + q_max)
                for end in range(low, high + 1):
                    candidate = max(previous_cost, problem.edge_cost(start * a, end * a, used - 1))
                    if candidate < current.get(end, math.inf):
                        current[end] = candidate
                        parents[used][end] = start
            previous = current
        objective = previous.get(total, math.inf)
        if not math.isfinite(objective):
            raise SolverError("DP found no feasible boundary vector")
        units = [total]
        end = total
        for used in range(c.chunk_count, 0, -1):
            try:
                end = parents[used][end]
            except KeyError as error:
                raise SolverError("DP predecessor chain is incomplete") from error
            units.append(end)
        units.reverse()
        return SolveResult(
            boundaries=tuple(value * a for value in units),
            objective=objective,
            solver=self.name,
            exact_on_domain=True,
            metadata={"transitions_budget_estimate": transitions},
        )
