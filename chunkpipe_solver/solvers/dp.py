from __future__ import annotations

import math
from typing import Any, NamedTuple

from ..domain import SolveResult, WorkloadProblem
from ..errors import SolverError
from .base import BoundarySolver


class Label(NamedTuple):
    forward: float
    backward: float
    start: int
    parent: int


def _pareto(labels: list[Label]) -> list[Label]:
    labels.sort(key=lambda item: (item.forward, item.backward))
    front: list[Label] = []
    for label in labels:
        if not front or label.backward < front[-1].backward:
            front.append(label)
    return front


class MinimaxDPSolver(BoundarySolver):
    """Exhaustive DP for ``max F + max B`` on the aligned grid.

    Each state ``(chunks used, end)`` keeps the Pareto front of
    ``(max F, max B)`` over its prefixes; the answer is the smallest sum on the
    final front.
    """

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
        layers: list[dict[int, list[Label]]] = [{0: [Label(-math.inf, -math.inf, -1, -1)]}]
        for used in range(1, c.chunk_count + 1):
            candidates: dict[int, list[Label]] = {}
            min_end = max(used * q_min, total - (c.chunk_count - used) * q_max)
            max_end = min(used * q_max, total - (c.chunk_count - used) * q_min)
            for start, labels in layers[-1].items():
                low = max(min_end, start + q_min)
                high = min(max_end, start + q_max)
                for end in range(low, high + 1):
                    forward, backward = problem.pass_costs(start * a, end * a, used - 1)
                    bucket = candidates.setdefault(end, [])
                    for index, label in enumerate(labels):
                        bucket.append(
                            Label(max(label.forward, forward), max(label.backward, backward), start, index)
                        )
            layers.append({end: _pareto(labels) for end, labels in candidates.items()})
        final = layers[-1].get(total)
        if not final:
            raise SolverError("DP found no feasible boundary vector")
        best_index = min(range(len(final)), key=lambda i: final[i].forward + final[i].backward)
        best = final[best_index]
        units = [total]
        end, index = total, best_index
        for used in range(c.chunk_count, 0, -1):
            label = layers[used][end][index]
            end, index = label.start, label.parent
            units.append(end)
        units.reverse()
        if units[0] != 0:
            raise SolverError("DP predecessor chain is incomplete")
        return SolveResult(
            boundaries=tuple(value * a for value in units),
            objective=best.forward + best.backward,
            solver=self.name,
            exact_on_domain=True,
            metadata={
                "forward_max": best.forward,
                "backward_max": best.backward,
                "transitions_budget_estimate": transitions,
            },
        )
