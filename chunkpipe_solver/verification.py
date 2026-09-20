from __future__ import annotations

import math
from typing import Any

from .domain import SolveResult, WorkloadProblem
from .errors import SolverError


def verify_result(problem: WorkloadProblem, result: SolveResult) -> dict[str, Any]:
    c = problem.constraints
    boundaries = result.boundaries
    structural_errors: list[str] = []
    if isinstance(result.objective, bool) or not isinstance(result.objective, (int, float)):
        structural_errors.append("reported objective must be a real number")
    elif not math.isfinite(result.objective):
        structural_errors.append("reported objective is not finite")
    if len(boundaries) != c.chunk_count + 1:
        structural_errors.append("boundary count mismatch")
    if any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        for value in boundaries
    ):
        structural_errors.append("boundaries must contain only finite real numbers")
    if structural_errors:
        raise SolverError("solution verification failed: " + "; ".join(structural_errors))

    errors: list[str] = []
    if not boundaries or abs(boundaries[0]) > 1e-7 or abs(boundaries[-1] - c.sequence_length) > 1e-7:
        errors.append("boundaries do not cover [0, sequence_length]")
    edge_records: list[dict[str, Any]] = []
    maximum = -math.inf
    for index, (start, end) in enumerate(zip(boundaries, boundaries[1:])):
        length = end - start
        if length <= 0:
            errors.append(f"chunk {index} is not strictly positive")
        if length < c.min_chunk_tokens - 1e-7 or length > c.max_chunk_tokens + 1e-7:
            errors.append(f"chunk {index} violates length bounds")
        if c.alignment > 1 and (start % c.alignment != 0 or end % c.alignment != 0):
            errors.append(f"chunk {index} violates alignment")
        elif result.solver in {"grid_threshold", "minimax_dp"} and (
            start % c.alignment != 0 or end % c.alignment != 0
        ):
            errors.append(f"chunk {index} violates alignment")
        recompute = problem._recompute(index)
        costs = {stage.name: stage.cost(start, end, recompute) for stage in problem.stages}
        if any(not math.isfinite(value) for value in costs.values()):
            errors.append(f"chunk {index} has a non-finite stage cost")
        bottleneck = max(costs.values())
        if math.isfinite(bottleneck):
            maximum = max(maximum, bottleneck)
        edge_records.append({
            "index": index,
            "start": start,
            "end": end,
            "length": length,
            "recompute": recompute,
            "bottleneck": bottleneck,
            "active_stages": problem.active_stages(start, end, index=index),
            "stage_costs": costs,
            "min_clipped": abs(length - c.min_chunk_tokens) <= 1e-7,
            "max_clipped": abs(length - c.max_chunk_tokens) <= 1e-7,
        })
    if math.isfinite(maximum) and math.isfinite(result.objective):
        if not math.isclose(maximum, result.objective, rel_tol=1e-12, abs_tol=0.0):
            errors.append("reported objective does not equal recomputed maximum")
    else:
        errors.append("recomputed objective is not finite")
    if errors:
        raise SolverError("solution verification failed: " + "; ".join(errors))
    return {
        "constraints_valid": True,
        "objective_recomputed": maximum,
        "max_objective_residual": maximum - result.objective,
        "chunks": edge_records,
    }
