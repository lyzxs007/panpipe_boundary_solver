from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from .errors import ConfigError, InfeasibleError


@dataclass(frozen=True)
class StageCost:
    name: str
    fixed: float
    linear: float
    pair: float
    routing: float = 0.0
    # Forward-only cost of running the stage's forward pass once more, which is
    # what activation recomputation adds for a checkpointed chunk. Each of these
    # is the exact forward FLOPs of the matching merged term, not a fraction of
    # it: ``linear``/``pair``/``routing`` remain forward+backward totals.
    forward_linear: float = 0.0
    forward_pair: float = 0.0
    forward_routing: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in (
            "fixed", "linear", "pair", "routing",
            "forward_linear", "forward_pair", "forward_routing",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ConfigError(f"stage {self.name}: {name} must be finite and nonnegative")

    @property
    def potential_linear(self) -> float:
        return self.linear + self.pair / 2.0

    def potential(self, position: float) -> float:
        return self.potential_linear * position + self.pair * position * position / 2.0

    def inverse_potential(self, value: float) -> float:
        return self._inverse_potential(self.linear, self.pair, value)

    @staticmethod
    def _inverse_potential(linear: float, pair: float, value: float) -> float:
        if value < 0:
            raise ValueError("potential value must be nonnegative")
        c = linear + pair / 2.0
        if pair == 0:
            if c == 0:
                return math.inf
            return value / c
        return 2.0 * value / (c + math.sqrt(c * c + 2.0 * pair * value))

    def _effective_coefficients(self, recompute: bool) -> tuple[float, float, float]:
        """Return the (linear, pair, routing) terms to charge for this stage.

        A checkpointed chunk re-runs the forward pass, so its cost is the merged
        forward+backward total plus the forward-only terms.
        """
        if not recompute:
            return self.linear, self.pair, self.routing
        return (
            self.linear + self.forward_linear,
            self.pair + self.forward_pair,
            self.routing + self.forward_routing,
        )

    def cost(self, start: float, end: float, recompute: bool = False) -> float:
        length = end - start
        if not math.isfinite(start) or not math.isfinite(end) or length <= 0:
            return math.inf
        linear, pair, routing = self._effective_coefficients(recompute)
        value = (
            self.fixed
            + (linear + pair / 2.0) * length
            + pair * length * (start + end) / 2.0
            + routing * math.sqrt(length)
        )
        return value if math.isfinite(value) else math.inf

    def max_end(self, start: float, threshold: float, cap: float, recompute: bool = False) -> float | None:
        if threshold < self.fixed:
            return None
        if self.cost(start, cap, recompute) <= threshold:
            return cap
        linear, pair, routing = self._effective_coefficients(recompute)
        if linear == 0 and pair == 0 and routing == 0:
            return cap
        if routing == 0:
            potential_linear = linear + pair / 2.0
            target = potential_linear * start + pair * start * start / 2.0 + threshold - self.fixed
            return min(cap, self._inverse_potential(linear, pair, target))

        low = start
        high = cap
        for _ in range(80):
            middle = (low + high) / 2.0
            if self.cost(start, middle, recompute) <= threshold:
                low = middle
            else:
                high = middle
        return low


@dataclass(frozen=True)
class ChunkConstraints:
    sequence_length: int
    chunk_count: int
    alignment: int
    min_chunk_tokens: int
    max_chunk_tokens: int

    def validate(self) -> None:
        for name in ("sequence_length", "chunk_count", "alignment", "min_chunk_tokens", "max_chunk_tokens"):
            value = getattr(self, name)
            if value <= 0:
                raise ConfigError(f"chunking.{name} must be positive")
        if self.min_chunk_tokens > self.max_chunk_tokens:
            raise InfeasibleError("minimum chunk length exceeds maximum chunk length")
        total = self.sequence_length
        if not self.chunk_count * self.min_chunk_tokens <= total <= self.chunk_count * self.max_chunk_tokens:
            raise InfeasibleError("chunk count and length bounds cannot cover the sequence")
        if total % self.alignment != 0:
            raise InfeasibleError("sequence length must be divisible by boundary alignment")
        q_min = math.ceil(self.min_chunk_tokens / self.alignment)
        q_max = math.floor(self.max_chunk_tokens / self.alignment)
        if self.chunk_count * q_min > total // self.alignment:
            raise InfeasibleError("aligned minimum lengths cannot cover the sequence")
        if self.chunk_count * q_max < total // self.alignment:
            raise InfeasibleError("aligned maximum lengths cannot cover the sequence")


@dataclass(frozen=True)
class RecomputePolicy:
    """ChunkPipe activation-recomputation policy.

    ``keep_activations_chunks`` chunks at the tail of the sequence keep their
    activations; the earlier ``chunk_count - keep_activations_chunks`` chunks are
    checkpointed and re-run their forward pass during backward.
    """

    keep_activations_chunks: int

    def recompute(self, index: int, chunk_count: int) -> bool:
        return index < chunk_count - self.keep_activations_chunks


@dataclass(frozen=True)
class WorkloadProblem:
    constraints: ChunkConstraints
    stages: tuple[StageCost, ...]
    metadata: dict[str, Any] = field(default_factory=dict)
    recompute: RecomputePolicy | None = None

    def validate(self) -> None:
        self.constraints.validate()
        if not self.stages:
            raise ConfigError("at least one pipeline stage is required")
        names = [stage.name for stage in self.stages]
        if len(names) != len(set(names)):
            raise ConfigError("pipeline stage names must be unique")
        length = self.constraints.sequence_length
        for stage in self.stages:
            if not math.isfinite(stage.cost(0, length)):
                raise ConfigError(f"stage {stage.name}: cost over the configured sequence is not finite")
            if self.recompute is not None and not math.isfinite(stage.cost(0, length, True)):
                raise ConfigError(
                    f"stage {stage.name}: recompute cost over the configured sequence is not finite"
                )

    def _recompute(self, index: int | None) -> bool:
        if self.recompute is None:
            return False
        if index is None:
            raise ConfigError("recompute policy is active but the chunk index was not supplied")
        return self.recompute.recompute(index, self.constraints.chunk_count)

    def edge_cost(self, start: float, end: float, index: int | None = None) -> float:
        recompute = self._recompute(index)
        return max(stage.cost(start, end, recompute) for stage in self.stages)

    def active_stages(self, start: float, end: float, tolerance: float = 1e-9, index: int | None = None) -> list[str]:
        recompute = self._recompute(index)
        costs = [(stage.name, stage.cost(start, end, recompute)) for stage in self.stages]
        maximum = max(value for _, value in costs)
        scale = max(1.0, abs(maximum))
        return [name for name, value in costs if maximum - value <= tolerance * scale]

    def max_end(self, start: float, threshold: float, cap: float, index: int | None = None) -> float | None:
        recompute = self._recompute(index)
        upper = cap
        for stage in self.stages:
            stage_upper = stage.max_end(start, threshold, cap, recompute)
            if stage_upper is None:
                return None
            upper = min(upper, stage_upper)
        return upper


@dataclass(frozen=True)
class SolveResult:
    boundaries: tuple[int | float, ...]
    objective: float
    solver: str
    exact_on_domain: bool
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def chunk_lengths(self) -> tuple[int | float, ...]:
        return tuple(right - left for left, right in zip(self.boundaries, self.boundaries[1:]))
