from __future__ import annotations

import unittest
from pathlib import Path

from chunkpipe_solver.pipeline import build_problem


ROOT = Path(__file__).resolve().parents[1]


class BuilderTest(unittest.TestCase):
    def test_static_glm_coefficients(self) -> None:
        problem = build_problem(ROOT / "examples/glm5_2_pp8_n8.yaml")
        self.assertEqual(len(problem.stages), 8)
        self.assertEqual(
            [stage.metadata["indexer_layers"] for stage in problem.stages],
            [4, 2, 2, 2, 3, 3, 3, 2],
        )
        self.assertEqual(
            [stage.pair for stage in problem.stages],
            [32768, 16384, 16384, 16384, 24576, 24576, 24576, 16384],
        )
        self.assertEqual(problem.constraints.min_chunk_tokens, 4096)

    def test_framework_independent_predeclared_input(self) -> None:
        raw = {
            "training": {"phase": "pretrain", "sequence_length": 4096},
            "parallel": {"pipeline_parallel": 2},
            "workload_model": {
                "objective_unit": "flops",
                "accounting": {"coefficient_source": "predeclared"},
                "coefficient_overrides": {"stages": [
                    {"name": "stage_0", "linear": 1000, "pair": 1},
                    {"name": "stage_1", "linear": 1200, "pair": 1},
                ]},
            },
            "chunking": {
                "chunk_count": {"mode": "fixed", "value": 4},
                "constraints": {
                    "alignment": 1,
                    "min_chunk_tokens": {"mode": "explicit", "value": 1},
                    "max_chunk_tokens": {"mode": "disabled"},
                },
            },
        }
        from chunkpipe_solver.config import InputConfig
        problem = build_problem(InputConfig(ROOT / "in_memory.yaml", raw))
        self.assertEqual(len(problem.stages), 2)
        self.assertEqual(problem.metadata["coefficient_source"], "predeclared")
        self.assertEqual(problem.metadata["model_source"], None)
        self.assertNotIn("pipeline_decoder_boundaries", problem.metadata)


if __name__ == "__main__":
    unittest.main()
