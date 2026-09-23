from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from ..domain import SolveResult, WorkloadProblem
from ..errors import SolverError
from .base import BoundarySolver


@dataclass(frozen=True)
class ReachStep:
    low: float
    high: float


class ContinuousThresholdSolver(BoundarySolver):
    name = "continuous_threshold"

    def solve(self, problem: WorkloadProblem, options: dict[str, Any]) -> SolveResult:
        problem.validate()
        c = problem.constraints
        if c.alignment != 1:
            raise SolverError("continuous_threshold requires chunking alignment: 1; use grid_threshold")
        if problem.recompute is not None:
            raise SolverError(
                "continuous_threshold does not support activation recomputation; "
                "use grid_threshold or minimax_dp"
            )
        rel_tol = float(options.get("relative_load_tolerance", 1e-10))
        abs_tol = float(options.get("absolute_load_tolerance", 1e-8))
        max_iterations = int(options.get("max_iterations", 200))

        seed = self._seed_boundaries(problem)
        high = max(problem.edge_cost(x, y) for x, y in zip(seed, seed[1:]))
        low = max(stage.fixed + stage.potential(c.sequence_length) / c.chunk_count for stage in problem.stages)
        feasible, steps = self.reach(problem, low)
        newton_steps = 0
        bisection_steps = 0
        if feasible:
            high = low
        else:
            newton_steps = 0
            bisection_steps = 0
            converged = False
            for _ in range(max_iterations):
                if high - low <= max(abs_tol, rel_tol * max(1.0, abs(high))):
                    converged = True
                    break
                middle = self._newton_candidate(problem, high, low, high)
                if middle is None:
                    middle = (low + high) / 2.0
                    bisection_steps += 1
                else:
                    newton_steps += 1
                feasible, candidate_steps = self.reach(problem, middle)
                if feasible:
                    high = middle
                    steps = candidate_steps
                else:
                    low = middle
            if not converged and high - low > max(abs_tol, rel_tol * max(1.0, abs(high))):
                raise SolverError("continuous threshold search did not converge")
            feasible, steps = self.reach(problem, high)
            if not feasible:
                for _ in range(64):
                    high = math.nextafter(high, math.inf)
                    feasible, steps = self.reach(problem, high)
                    if feasible:
                        break
        if not feasible:
            raise SolverError("failed to recover a feasible continuous threshold")
        boundaries = self.backtrack(problem, high, steps, abs_tol, rel_tol)
        objective = max(problem.edge_cost(x, y) for x, y in zip(boundaries, boundaries[1:]))
        high = max(high, objective)
        return SolveResult(
            boundaries=tuple(boundaries),
            objective=objective,
            solver=self.name,
            exact_on_domain=False,
            metadata={
                "threshold_lower": low,
                "threshold_upper": high,
                "threshold_search": "safeguarded_newton_bisection",
                "newton_steps": newton_steps,
                "bisection_steps": bisection_steps,
            },
        )

    def reach(
        self, problem: WorkloadProblem, threshold: float
    ) -> tuple[bool, list[ReachStep]]:
        c = problem.constraints
        steps = [ReachStep(0.0, 0.0)]
        for used in range(c.chunk_count):
            current = steps[-1]
            low_x, high_x = current.low, current.high
            if problem.edge_cost(low_x, low_x + c.min_chunk_tokens) > threshold:
                return False, steps
            if problem.edge_cost(high_x, high_x + c.min_chunk_tokens) <= threshold:
                predecessor_high = high_x
            else:
                left, right = low_x, high_x
                for _ in range(80):
                    middle = (left + right) / 2.0
                    if problem.edge_cost(middle, middle + c.min_chunk_tokens) <= threshold:
                        left = middle
                    else:
                        right = middle
                predecessor_high = left
            max_cap = min(c.sequence_length, predecessor_high + c.max_chunk_tokens)
            edge_high = problem.max_end(predecessor_high, threshold, max_cap)
            if edge_high is None:
                return False, steps
            next_low = low_x + c.min_chunk_tokens
            next_high = min(predecessor_high + c.max_chunk_tokens, edge_high)
            remaining = c.chunk_count - used - 1
            next_low = max(next_low, c.sequence_length - remaining * c.max_chunk_tokens)
            next_high = min(next_high, c.sequence_length - remaining * c.min_chunk_tokens)
            if next_low > next_high:
                return False, steps
            steps.append(ReachStep(next_low, next_high))
        return steps[-1].low <= c.sequence_length <= steps[-1].high, steps

    def backtrack(
        self,
        problem: WorkloadProblem,
        threshold: float,
        steps: list[ReachStep],
        absolute_load_tolerance: float,
        relative_load_tolerance: float,
    ) -> list[float]:
        c = problem.constraints
        result = [float(c.sequence_length)]
        end = float(c.sequence_length)
        for used in range(c.chunk_count, 0, -1):
            interval = steps[used - 1]
            low = max(interval.low, end - c.max_chunk_tokens)
            high = min(interval.high, end - c.min_chunk_tokens)
            if low > high:
                raise SolverError("continuous backtracking found no legal predecessor")
            start = high
            cost = problem.edge_cost(start, end)
            load_tolerance = max(
                absolute_load_tolerance,
                relative_load_tolerance * max(1.0, abs(threshold), abs(cost)),
            )
            if cost > threshold + load_tolerance:
                raise SolverError("continuous backtracking violated the threshold")
            result.append(start)
            end = start
        result.reverse()
        result[0] = 0.0
        return result

    @staticmethod
    def _newton_candidate(
        problem: WorkloadProblem, threshold: float, low: float, high: float
    ) -> float | None:
        c = problem.constraints
        position = 0.0
        derivative = 0.0
        for _ in range(c.chunk_count):
            max_cap = position + c.sequence_length
            stage_ends = [stage.max_end(position, threshold, max_cap) for stage in problem.stages]
            if any(value is None for value in stage_ends):
                return None
            upper = min(float(value) for value in stage_ends if value is not None)
            active = [
                index for index, value in enumerate(stage_ends)
                if value is not None and math.isclose(value, upper, rel_tol=1e-12, abs_tol=1e-10)
            ]
            if len(active) != 1:
                return None
            next_position = upper
            if next_position - position < c.min_chunk_tokens:
                return None
            stage = problem.stages[active[0]]
            length = next_position - position
            route_slope = stage.routing / (2.0 * math.sqrt(length)) if stage.routing else 0.0
            start_slope = stage.potential_linear + stage.pair * position + route_slope
            end_slope = stage.potential_linear + stage.pair * next_position + route_slope
            if end_slope <= 0:
                return None
            derivative = (1.0 + start_slope * derivative) / end_slope
            position = next_position
        residual = position - c.sequence_length
        if not math.isfinite(derivative) or derivative <= 0 or residual <= 0:
            return None
        candidate = threshold - residual / derivative
        guard = max(1e-15, 1e-6 * (high - low))
        if not low + guard < candidate < high - guard:
            return None
        return candidate

    @staticmethod
    def _seed_boundaries(problem: WorkloadProblem) -> list[float]:
        c = problem.constraints
        return [c.sequence_length * index / c.chunk_count for index in range(c.chunk_count + 1)]
