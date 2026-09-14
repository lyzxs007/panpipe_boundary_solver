from __future__ import annotations

import itertools
import math
import unittest

from chunkpipe_solver.domain import ChunkConstraints, SolveResult, StageCost, WorkloadProblem
from chunkpipe_solver.errors import ConfigError, SolverError
from chunkpipe_solver.registry import create_solver
from chunkpipe_solver.solvers.closed_form import ClosedFormSolver
from chunkpipe_solver.solvers.continuous import ContinuousThresholdSolver
from chunkpipe_solver.solvers.dp import MinimaxDPSolver
from chunkpipe_solver.solvers.grid import GridThresholdSolver
from chunkpipe_solver.verification import verify_result


class SolverTest(unittest.TestCase):
    def test_stage_cost_avoids_potential_cancellation(self) -> None:
        stage = StageCost("p0", 0.0, 0.0, 1.0)
        self.assertEqual(stage.cost(10_000_000_000, 10_000_000_001), 10_000_000_001.0)

    def test_routing_inverse_avoids_quartic_overflow(self) -> None:
        stage = StageCost("p0", 0.0, 0.0, 1e-320, 1.0)
        result = stage.max_end(0.0, 1e70, 1e160)
        self.assertIsNotNone(result)
        self.assertTrue(math.isfinite(result))

    def test_closed_form_equalizes_potential(self) -> None:
        problem = WorkloadProblem(
            ChunkConstraints(1024, 8, 1, 1, 1024),
            (StageCost("p0", 3.0, 100.0, 2.0),),
        )
        result = ClosedFormSolver().solve(problem, {})
        self.assertFalse(result.exact_on_domain)
        increments = [
            problem.stages[0].potential(y) - problem.stages[0].potential(x)
            for x, y in zip(result.boundaries, result.boundaries[1:])
        ]
        self.assertLess((max(increments) - min(increments)) / max(increments), 1e-12)

    def test_grid_matches_dp_and_bruteforce(self) -> None:
        problem = WorkloadProblem(
            ChunkConstraints(24, 4, 2, 4, 10),
            (
                StageCost("p0", 0, 13, 3, 2),
                StageCost("p1", 1, 17, 1, 0),
            ),
        )
        grid = GridThresholdSolver().solve(problem, {"absolute_load_tolerance": 1e-10})
        dp = MinimaxDPSolver().solve(problem, {"max_grid_states": 100000})
        candidates = []
        for inner in itertools.combinations(range(2, 24, 2), 3):
            boundaries = (0, *inner, 24)
            lengths = [y - x for x, y in zip(boundaries, boundaries[1:])]
            if all(4 <= length <= 10 for length in lengths):
                candidates.append(max(problem.edge_cost(x, y) for x, y in zip(boundaries, boundaries[1:])))
        brute = min(candidates)
        self.assertTrue(math.isclose(grid.objective, brute, rel_tol=0, abs_tol=1e-9))
        self.assertTrue(math.isclose(dp.objective, brute, rel_tol=0, abs_tol=1e-9))

    def test_continuous_matches_closed_form(self) -> None:
        problem = WorkloadProblem(
            ChunkConstraints(1024, 8, 1, 1, 1024),
            (StageCost("p0", 3.0, 100.0, 2.0),),
        )
        closed = ClosedFormSolver().solve(problem, {})
        continuous = ContinuousThresholdSolver().solve(
            problem,
            {"relative_load_tolerance": 1e-13, "absolute_load_tolerance": 1e-10},
        )
        self.assertTrue(math.isclose(continuous.objective, closed.objective, rel_tol=1e-11))
        for actual, expected in zip(continuous.boundaries, closed.boundaries):
            self.assertTrue(math.isclose(actual, expected, rel_tol=0, abs_tol=1e-7))

    def test_continuous_certificate_upper_bounds_returned_objective(self) -> None:
        problem = WorkloadProblem(
            ChunkConstraints(5, 3, 1, 1, 5),
            (StageCost("p0", 0.0, 1.0, 0.0, 0.1),),
        )
        result = ContinuousThresholdSolver().solve(problem, {})
        self.assertLessEqual(result.objective, result.metadata["threshold_upper"])
        verify_result(problem, result)

    def test_continuous_handles_routing_and_active_length_bounds(self) -> None:
        problem = WorkloadProblem(
            ChunkConstraints(10, 2, 1, 4, 6),
            (StageCost("p0", 0.0, 0.0, 2.0, 1.0),),
        )
        result = ContinuousThresholdSolver().solve(
            problem,
            {"relative_load_tolerance": 1e-13, "absolute_load_tolerance": 1e-12},
        )
        verify_result(problem, result)
        self.assertTrue(math.isclose(result.objective, 70.0, rel_tol=0, abs_tol=1e-8))
        self.assertTrue(math.isclose(result.boundaries[1], 6.0, rel_tol=0, abs_tol=1e-8))

    def test_auto_uses_integer_grid_when_alignment_is_one(self) -> None:
        problem = WorkloadProblem(
            ChunkConstraints(5, 2, 1, 1, 4),
            (StageCost("p0", 0.0, 0.0, 1.0),),
        )
        solver = create_solver("auto", problem, {"prefer_closed_form": True})
        self.assertIsInstance(solver, GridThresholdSolver)
        result = solver.solve(problem, {})
        verify_result(problem, result)
        self.assertEqual(result.boundaries, (0, 3, 5))
        self.assertEqual(result.objective, 9.0)

    def test_auto_falls_back_when_closed_form_violates_length_bounds(self) -> None:
        problem = WorkloadProblem(
            ChunkConstraints(10, 2, 1, 4, 6),
            (StageCost("p0", 0.0, 0.0, 2.0),),
        )
        self.assertIsInstance(create_solver("auto", problem, {}), GridThresholdSolver)

    def test_continuous_rejects_aligned_grid_domain(self) -> None:
        problem = WorkloadProblem(
            ChunkConstraints(4, 2, 2, 1, 3),
            (StageCost("p0", 0.0, 0.0, 1.0),),
        )
        with self.assertRaisesRegex(SolverError, "grid_threshold"):
            ContinuousThresholdSolver().solve(problem, {})

    def test_continuous_accepts_last_iteration_convergence(self) -> None:
        problem = WorkloadProblem(
            ChunkConstraints(10, 2, 1, 4, 6),
            (StageCost("p0", 0.0, 0.0, 2.0, 1.0),),
        )
        result = ContinuousThresholdSolver().solve(
            problem,
            {"absolute_load_tolerance": 20.0, "relative_load_tolerance": 0.0, "max_iterations": 1},
        )
        verify_result(problem, result)

    def test_safeguarded_newton_accelerates_heterogeneous_case(self) -> None:
        problem = WorkloadProblem(
            ChunkConstraints(100, 4, 1, 1, 100),
            (
                StageCost("p0", 0.0, 40.04257233964084, 3.8281613865021376, 1.1874480608825566),
                StageCost("p1", 0.0, 13.906463907728366, 0.8715960011339909, 0.0),
            ),
        )
        result = ContinuousThresholdSolver().solve(
            problem,
            {"relative_load_tolerance": 1e-12, "absolute_load_tolerance": 1e-10},
        )
        verify_result(problem, result)
        self.assertGreater(result.metadata["newton_steps"], 0)
        self.assertGreaterEqual(result.metadata["bisection_steps"], 0)

    def test_grid_zero_tolerance_terminates_at_float_adjacency(self) -> None:
        problem = WorkloadProblem(
            ChunkConstraints(8, 2, 1, 1, 7),
            (StageCost("p0", 0.0, 1.0, 1.0),),
        )
        grid = GridThresholdSolver().solve(
            problem,
            {"absolute_load_tolerance": 0.0, "relative_load_tolerance": 0.0, "max_iterations": 200},
        )
        dp = MinimaxDPSolver().solve(problem, {"max_grid_states": 1000})
        self.assertEqual(grid.objective, dp.objective)

    def test_grid_recovers_endpoint_lost_by_inverse_rounding(self) -> None:
        stage = StageCost(
            "p0",
            8.022650611681835,
            8.843055044127389e-12,
            2.6003059159945993e-14,
        )
        start = 623347347957
        end = 623348236556
        threshold = stage.cost(start, end)
        problem = WorkloadProblem(
            ChunkConstraints(end, 1, 1, 1, end),
            (stage,),
        )
        solver = GridThresholdSolver()
        maximum = stage.max_end(start, threshold, end + 100)
        self.assertLess(maximum, end)
        synthetic = WorkloadProblem(
            ChunkConstraints(end - start, 1, 1, 1, end - start),
            (StageCost("shifted", stage.fixed, stage.linear + stage.pair * start, stage.pair),),
        )
        feasible, steps = solver.reach(synthetic, threshold)
        self.assertTrue(feasible)
        boundaries = solver.backtrack(synthetic, threshold, steps)
        self.assertEqual(boundaries[-1], end - start)

    def test_grid_loose_tolerance_still_finds_exact_grid_optimum(self) -> None:
        problem = WorkloadProblem(
            ChunkConstraints(9, 5, 1, 1, 5),
            (
                StageCost("p0", 0.3, 7.0, 0.2, 5.0),
                StageCost("p1", 2.0, 1.0, 4.0, 0.4),
            ),
        )
        grid = GridThresholdSolver().solve(problem, {"absolute_load_tolerance": 1.0})
        dp = MinimaxDPSolver().solve(problem, {"max_grid_states": 100000})
        self.assertEqual(grid.objective, dp.objective)
        self.assertTrue(grid.exact_on_domain)

    def test_dp_budget_uses_reachable_transition_count(self) -> None:
        problem = WorkloadProblem(
            ChunkConstraints(200, 200, 1, 1, 1),
            (StageCost("p0", 0.0, 1.0, 0.0),),
        )
        result = MinimaxDPSolver().solve(problem, {"max_grid_states": 200})
        self.assertEqual(result.metadata["transitions_budget_estimate"], 200)

    def test_verifier_rejects_small_relative_objective_error(self) -> None:
        problem = WorkloadProblem(
            ChunkConstraints(2, 2, 1, 1, 1),
            (StageCost("p0", 0.0, 1e-12, 0.0),),
        )
        with self.assertRaisesRegex(SolverError, "objective"):
            verify_result(problem, SolveResult((0, 1, 2), 0.0, "bad", False))

    def test_verifier_rejects_malformed_boundaries(self) -> None:
        problem = WorkloadProblem(
            ChunkConstraints(2, 2, 1, 1, 1),
            (StageCost("p0", 0.0, 1.0, 0.0),),
        )
        for boundaries in ((0, "bad", 2), (0, None, 2), (0, True, 2)):
            with self.subTest(boundaries=boundaries):
                with self.assertRaisesRegex(SolverError, "finite real numbers"):
                    verify_result(problem, SolveResult(boundaries, 1.0, "bad", False))

    def test_verifier_rejects_nonfinite_result(self) -> None:
        problem = WorkloadProblem(
            ChunkConstraints(10, 2, 1, 1, 9),
            (StageCost("p0", 0.0, 1.0, 1.0, 1.0),),
        )
        with self.assertRaisesRegex(SolverError, "finite"):
            verify_result(problem, SolveResult((0.0, math.nan, 10.0), math.nan, "bad", False))

    def test_problem_rejects_duplicate_stage_names(self) -> None:
        problem = WorkloadProblem(
            ChunkConstraints(10, 2, 1, 1, 9),
            (
                StageCost("duplicate", 0.0, 10.0, 0.0),
                StageCost("duplicate", 0.0, 1.0, 0.0),
            ),
        )
        with self.assertRaisesRegex(ConfigError, "unique"):
            problem.validate()

    def test_problem_rejects_overflowing_costs(self) -> None:
        problem = WorkloadProblem(
            ChunkConstraints(10, 2, 1, 1, 9),
            (StageCost("p0", 1e308, 1e308, 0.0),),
        )
        with self.assertRaisesRegex(ConfigError, "not finite"):
            problem.validate()


if __name__ == "__main__":
    unittest.main()
