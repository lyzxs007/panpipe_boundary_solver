from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from ..domain import SolveResult, WorkloadProblem
from ..errors import SolverError
from .base import BoundarySolver


@dataclass(frozen=True)
class GridStep:
    low: int
    high: int


class GridThresholdSolver(BoundarySolver):
    name = "grid_threshold"

    def solve(self, problem: WorkloadProblem, options: dict[str, Any]) -> SolveResult:
        problem.validate()
        c = problem.constraints
        alignment = c.alignment
        total = c.sequence_length // alignment
        q_min = math.ceil(c.min_chunk_tokens / alignment)
        q_max = math.floor(c.max_chunk_tokens / alignment)
        seed = self._seed_units(total, c.chunk_count, q_min, q_max)
        seed_boundaries = [alignment * value for value in seed]
        high = max(
            problem.edge_cost(x, y, i)
            for i, (x, y) in enumerate(zip(seed_boundaries, seed_boundaries[1:]))
        )
        low = max(stage.fixed + stage.potential(c.sequence_length) / c.chunk_count for stage in problem.stages)
        max_iterations = int(options.get("max_iterations", 200))
        rel_tol = float(options.get("relative_load_tolerance", 1e-13))
        abs_tol = float(options.get("absolute_load_tolerance", 1e-6))

        feasible, steps = self.reach(problem, low)
        if feasible:
            high = low
        else:
            for _ in range(max_iterations):
                if high - low <= max(abs_tol, rel_tol * max(1.0, abs(high))):
                    break
                middle = (low + high) / 2.0
                if middle == low or middle == high:
                    break
                feasible, candidate_steps = self.reach(problem, middle)
                if feasible:
                    high = middle
                    steps = candidate_steps
                else:
                    low = middle
            feasible, steps = self.reach(problem, high)
        if not feasible:
            high = math.nextafter(high, math.inf)
            feasible, steps = self.reach(problem, high)
        if not feasible:
            raise SolverError("failed to recover a feasible grid threshold")

        # A finite grid has an optimum equal to one of its edge costs. Finish with
        # floating-point adjacency search even when the user requested a loose
        # outer tolerance, so that tolerance affects speed rather than optimality.
        if self.reach(problem, low)[0]:
            high = low
        else:
            for _ in range(256):
                middle = (low + high) / 2.0
                if middle == low or middle == high:
                    break
                if self.reach(problem, middle)[0]:
                    high = middle
                else:
                    low = middle
        feasible, steps = self.reach(problem, high)
        if not feasible:
            raise SolverError("failed to recover the exact grid threshold")
        units = self.backtrack(problem, high, steps)
        boundaries = [value * alignment for value in units]
        objective = max(
            problem.edge_cost(x, y, i)
            for i, (x, y) in enumerate(zip(boundaries, boundaries[1:]))
        )
        previous = math.nextafter(objective, -math.inf)
        previous_feasible = self.reach(problem, previous)[0]
        return SolveResult(
            boundaries=tuple(boundaries),
            objective=objective,
            solver=self.name,
            exact_on_domain=not previous_feasible,
            metadata={
                "threshold_lower": low,
                "threshold_upper": high,
                "previous_float_threshold": previous,
                "previous_float_threshold_feasible": previous_feasible,
            },
        )

    def reach(self, problem: WorkloadProblem, threshold: float) -> tuple[bool, list[GridStep]]:
        c = problem.constraints
        a = c.alignment
        total = c.sequence_length // a
        q_min = math.ceil(c.min_chunk_tokens / a)
        q_max = math.floor(c.max_chunk_tokens / a)
        steps = [GridStep(0, 0)]
        for used in range(c.chunk_count):
            current = steps[-1]
            if problem.edge_cost(current.low * a, (current.low + q_min) * a, used) > threshold:
                return False, steps
            if problem.edge_cost(current.high * a, (current.high + q_min) * a, used) <= threshold:
                predecessor_high = current.high
            else:
                left, right = current.low, current.high
                while left < right:
                    middle = (left + right + 1) // 2
                    if problem.edge_cost(middle * a, (middle + q_min) * a, used) <= threshold:
                        left = middle
                    else:
                        right = middle - 1
                predecessor_high = left
            cap_units = min(total, predecessor_high + q_max)
            max_end = problem.max_end(predecessor_high * a, threshold, cap_units * a, used)
            if max_end is None:
                return False, steps
            edge_high = min(cap_units, max(predecessor_high, math.floor(max_end / a)))
            while edge_high < cap_units and problem.edge_cost(
                predecessor_high * a, (edge_high + 1) * a, used
            ) <= threshold:
                edge_high += 1
            while edge_high >= predecessor_high + q_min and problem.edge_cost(
                predecessor_high * a, edge_high * a, used
            ) > threshold:
                edge_high -= 1
            next_low = current.low + q_min
            next_high = min(predecessor_high + q_max, edge_high)
            remaining = c.chunk_count - used - 1
            next_low = max(next_low, total - remaining * q_max)
            next_high = min(next_high, total - remaining * q_min)
            if next_low > next_high:
                return False, steps
            steps.append(GridStep(next_low, next_high))
        return steps[-1].low <= total <= steps[-1].high, steps

    def backtrack(self, problem: WorkloadProblem, threshold: float, steps: list[GridStep]) -> list[int]:
        c = problem.constraints
        a = c.alignment
        q_min = math.ceil(c.min_chunk_tokens / a)
        q_max = math.floor(c.max_chunk_tokens / a)
        result = [c.sequence_length // a]
        end = result[0]
        for used in range(c.chunk_count, 0, -1):
            interval = steps[used - 1]
            low = max(interval.low, end - q_max)
            high = min(interval.high, end - q_min)
            if low > high:
                raise SolverError("grid backtracking found no legal predecessor")
            start = high
            if problem.edge_cost(start * a, end * a, used - 1) > threshold:
                raise SolverError("grid backtracking violated the threshold")
            result.append(start)
            end = start
        result.reverse()
        return result

    @staticmethod
    def _seed_units(total: int, count: int, q_min: int, q_max: int) -> list[int]:
        lengths = [q_min] * count
        remaining = total - count * q_min
        capacity = q_max - q_min
        for index in range(count):
            add = min(capacity, remaining // (count - index))
            lengths[index] += add
            remaining -= add
        if remaining:
            for index in range(count):
                add = min(capacity - (lengths[index] - q_min), remaining)
                lengths[index] += add
                remaining -= add
                if remaining == 0:
                    break
        boundaries = [0]
        for length in lengths:
            boundaries.append(boundaries[-1] + length)
        return boundaries
