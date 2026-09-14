from __future__ import annotations

import copy
import unittest
from pathlib import Path

from chunkpipe_solver.builder import build_static_problem
from chunkpipe_solver.config import InputConfig, load_config
from chunkpipe_solver.domain import ChunkConstraints, SolveResult, StageCost, WorkloadProblem
from chunkpipe_solver.errors import ConfigError, InfeasibleError
from chunkpipe_solver.serialization import problem_snapshot, solution_document


ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples/glm5_2_pp4_n8.yaml"


class ContractTest(unittest.TestCase):
    def test_invalid_indexshare_stage_start_is_rejected(self) -> None:
        loaded = load_config(EXAMPLE)
        raw = copy.deepcopy(loaded.raw)
        raw["parallel"]["pipeline_partition"]["decoder_layer_boundaries"] = [0, 19, 38, 58, 78]
        with self.assertRaisesRegex(ConfigError, "IndexShare"):
            build_static_problem(InputConfig(loaded.path, raw))

    def test_override_stage_count_must_match_pipeline_parallel(self) -> None:
        loaded = load_config(ROOT / "examples/glm5_2_document_example.yaml")
        raw = copy.deepcopy(loaded.raw)
        raw["workload_model"]["coefficient_overrides"]["stages"].pop()
        with self.assertRaisesRegex(ConfigError, "stage count"):
            build_static_problem(InputConfig(loaded.path, raw))

    def test_infeasible_alignment_is_rejected(self) -> None:
        constraints = ChunkConstraints(
            sequence_length=10,
            chunk_count=2,
            alignment=4,
            min_chunk_tokens=1,
            max_chunk_tokens=9,
        )
        with self.assertRaisesRegex(InfeasibleError, "divisible"):
            constraints.validate()

    def test_objective_unit_round_trips_to_outputs(self) -> None:
        problem = WorkloadProblem(
            constraints=ChunkConstraints(8, 2, 1, 1, 7),
            stages=(StageCost("p0", 0.0, 2.0, 1.0),),
            metadata={"objective_unit": "equivalent_flops"},
        )
        result = SolveResult((0, 5, 8), 25.0, "test", False)
        verification = {
            "constraints_valid": True,
            "max_objective_residual": 0.0,
            "chunks": [],
        }
        self.assertEqual(
            solution_document(problem, result, verification)["objective"]["unit"],
            "equivalent_flops",
        )
        self.assertEqual(problem_snapshot(problem)["objective_unit"], "equivalent_flops")


if __name__ == "__main__":
    unittest.main()
