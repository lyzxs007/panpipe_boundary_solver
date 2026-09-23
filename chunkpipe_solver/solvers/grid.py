from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import Any, Callable

from ..domain import PassLimits, SolveResult, WorkloadProblem
from ..errors import SolverError
from .base import BoundarySolver


@dataclass(frozen=True)
class GridStep:
    low: int
    high: int


@dataclass(frozen=True)
class ScaledSolve:
    """Smallest feasible scale ``tau`` for a family of limits ``limits_of(tau)``.

    ``lower`` is infeasible or an averaging lower bound, ``upper`` is feasible.
    """

    lower: float
    upper: float
    boundaries: tuple[int, ...]
    forward: float
    backward: float

    @property
    def objective(self) -> float:
        return self.forward + self.backward


class GridThresholdSolver(BoundarySolver):
    """Exact minimizer of ``max F + max B`` on the aligned grid.

    For limits ``(tau, theta * tau)`` feasibility is monotone in ``tau``, so
    ``g(theta)``, the smallest feasible ``tau``, is found by bisection over the
    reach test. The optimum is ``min_theta (1 + theta) g(theta)``.
    ``g`` is nonincreasing and ``theta g(theta)`` is nondecreasing, so an
    interval ``[t1, t2]`` has lower bound ``g(t2) + t1 g(t1)``; branch and bound
    over ``theta`` closes the gap between that bound and the best split found.
    """

    name = "grid_threshold"

    def solve(self, problem: WorkloadProblem, options: dict[str, Any]) -> SolveResult:
        problem.validate()
        c = problem.constraints
        alignment = c.alignment
        total = c.sequence_length // alignment
        q_min = math.ceil(c.min_chunk_tokens / alignment)
        q_max = math.floor(c.max_chunk_tokens / alignment)
        seed = [alignment * value for value in self._seed_units(total, c.chunk_count, q_min, q_max)]
        seed_forward, seed_backward = problem.pass_maxima(seed)
        low_forward, low_backward = problem.pass_lower_bounds()
        max_iterations = int(options.get("max_iterations", 200))
        max_nodes = int(options.get("max_ratio_nodes", 400))
        rel_tol = float(options.get("relative_load_tolerance", 1e-13))
        abs_tol = float(options.get("absolute_load_tolerance", 1e-6))

        def minimize(limits_of: Callable[[float], PassLimits], low: float, high: float) -> ScaledSolve:
            return self._minimize(problem, limits_of, low, high, max_iterations)

        forward_only = minimize(
            lambda tau: PassLimits(tau, math.inf), low_forward, seed_forward
        )
        backward_only = minimize(
            lambda tau: PassLimits(math.inf, tau), low_backward, seed_backward
        )
        candidates = [forward_only, backward_only]
        nodes = 0
        lower_bound = max(forward_only.lower + backward_only.lower, 0.0)

        if not (problem.forward_is_zero() or problem.backward_is_zero()) and forward_only.upper > 0 and backward_only.upper > 0:
            best = min(candidates, key=lambda item: item.objective)
            upper = best.objective
            forward_floor = max(forward_only.lower, math.ulp(forward_only.upper))
            backward_floor = max(backward_only.lower, math.ulp(backward_only.upper))
            ratio_low = backward_floor / max(upper - backward_floor, math.ulp(upper))
            ratio_high = max(upper - forward_floor, 0.0) / forward_floor
            ratio_low = min(ratio_low, ratio_high)
            cache: dict[float, ScaledSolve] = {}

            def evaluate(ratio: float) -> ScaledSolve:
                if ratio not in cache:
                    cache[ratio] = minimize(
                        lambda tau: PassLimits(tau, ratio * tau),
                        max(low_forward, low_backward / ratio),
                        max(seed_forward, seed_backward / ratio),
                    )
                    candidates.append(cache[ratio])
                return cache[ratio]

            def bound(left: float, right: float) -> float:
                return evaluate(right).lower + left * evaluate(left).lower

            heap = [(bound(ratio_low, ratio_high), ratio_low, ratio_high)]
            nodes = 2
            # Smallest bound among intervals that were pruned or cannot be split further.
            closed = math.inf
            while heap:
                best = min(candidates, key=lambda item: item.objective)
                tolerance = max(abs_tol, rel_tol * abs(best.objective))
                node_bound, left, right = heap[0]
                if node_bound >= best.objective - tolerance or nodes >= max_nodes:
                    break
                heapq.heappop(heap)
                middle = math.sqrt(left) * math.sqrt(right)
                if not left < middle < right:
                    closed = min(closed, node_bound)
                    continue
                nodes += 1
                for a, b in ((left, middle), (middle, right)):
                    child = bound(a, b)
                    if child < best.objective - tolerance:
                        heapq.heappush(heap, (child, a, b))
                    else:
                        closed = min(closed, child)
            lower_bound = min(heap[0][0] if heap else math.inf, closed)

        best = min(candidates, key=lambda item: item.objective)
        tolerance = max(abs_tol, rel_tol * abs(best.objective))
        lower_bound = min(lower_bound, best.objective)
        gap = best.objective - lower_bound
        return SolveResult(
            boundaries=best.boundaries,
            objective=best.objective,
            solver=self.name,
            exact_on_domain=gap <= tolerance,
            metadata={
                "forward_max": best.forward,
                "backward_max": best.backward,
                "lower_bound": lower_bound,
                "gap": gap,
                "tolerance": tolerance,
                "ratio_nodes": nodes,
                "min_forward_max": forward_only.upper,
                "min_backward_max": backward_only.upper,
            },
        )

    def _minimize(
        self,
        problem: WorkloadProblem,
        limits_of: Callable[[float], PassLimits],
        low: float,
        high: float,
        max_iterations: int,
    ) -> ScaledSolve:
        low = max(low, 0.0)
        high = max(high, low)
        feasible, steps = self.reach(problem, limits_of(low))
        if feasible:
            high = low
        else:
            grow = 0
            while True:
                feasible, steps = self.reach(problem, limits_of(high))
                if feasible:
                    break
                grow += 1
                if grow > 64 or not math.isfinite(high):
                    raise SolverError("failed to recover a feasible grid split")
                high = math.nextafter(high, math.inf) if grow == 1 else high * 2.0 + math.ulp(1.0)
            for _ in range(max_iterations):
                middle = (low + high) / 2.0
                if middle == low or middle == high:
                    break
                candidate, candidate_steps = self.reach(problem, limits_of(middle))
                if candidate:
                    high = middle
                    steps = candidate_steps
                else:
                    low = middle
        units = self.backtrack(problem, limits_of(high), steps)
        a = problem.constraints.alignment
        boundaries = tuple(value * a for value in units)
        forward, backward = problem.pass_maxima(boundaries)
        return ScaledSolve(low, high, boundaries, forward, backward)

    def reach(self, problem: WorkloadProblem, limits: PassLimits) -> tuple[bool, list[GridStep]]:
        c = problem.constraints
        a = c.alignment
        total = c.sequence_length // a
        q_min = math.ceil(c.min_chunk_tokens / a)
        q_max = math.floor(c.max_chunk_tokens / a)
        steps = [GridStep(0, 0)]
        for used in range(c.chunk_count):
            current = steps[-1]
            if not problem.within_limits(current.low * a, (current.low + q_min) * a, limits, used):
                return False, steps
            if problem.within_limits(current.high * a, (current.high + q_min) * a, limits, used):
                predecessor_high = current.high
            else:
                left, right = current.low, current.high
                while left < right:
                    middle = (left + right + 1) // 2
                    if problem.within_limits(middle * a, (middle + q_min) * a, limits, used):
                        left = middle
                    else:
                        right = middle - 1
                predecessor_high = left
            cap_units = min(total, predecessor_high + q_max)
            max_end = problem.pass_max_end(predecessor_high * a, limits, cap_units * a, used)
            if max_end is None:
                return False, steps
            edge_high = min(cap_units, max(predecessor_high, math.floor(max_end / a)))
            while edge_high < cap_units and problem.within_limits(
                predecessor_high * a, (edge_high + 1) * a, limits, used
            ):
                edge_high += 1
            while edge_high >= predecessor_high + q_min and not problem.within_limits(
                predecessor_high * a, edge_high * a, limits, used
            ):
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

    def backtrack(self, problem: WorkloadProblem, limits: PassLimits, steps: list[GridStep]) -> list[int]:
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
            if not problem.within_limits(start * a, end * a, limits, used - 1):
                raise SolverError("grid backtracking violated the pass limits")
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
