from __future__ import annotations

import unittest
from pathlib import Path

from chunkpipe_solver.pipeline import build_problem


ROOT = Path(__file__).resolve().parents[1]


class BuilderTest(unittest.TestCase):
    def test_static_glm_coefficients(self) -> None:
        problem = build_problem(ROOT / "examples/glm5_2_pp4_n8.yaml")
        self.assertEqual(len(problem.stages), 4)
        self.assertEqual([stage.metadata["indexer_layers"] for stage in problem.stages], [6, 5, 5, 5])
        self.assertEqual([stage.pair for stage in problem.stages], [49152, 40960, 40960, 40960])
        self.assertEqual(problem.constraints.min_chunk_tokens, 4096)


if __name__ == "__main__":
    unittest.main()
