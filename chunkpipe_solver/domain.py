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
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("fixed", "linear", "pair", "routing"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ConfigError(f"stage {self.name}: {name} must be finite and nonnegative")

    @property
    def potential_linear(self) -> float:
        return self.linear + self.pair / 2.0

    def potential(self, position: float) -> float:
        return self.potential_linear * position + self.pair * position * position / 2.0

    def inverse_potential(self, value: float) -> float:
        if value < 0:
            raise ValueError("potential value must be nonnegative")
        c = self.potential_linear
        if self.pair == 0:
            if c == 0:
                return math.inf
            return value / c
        return 2.0 * value / (c + math.sqrt(c * c + 2.0 * self.pair * value))

    def cost(self, start: float, end: float) -> float:
        length = end - start
        if not math.isfinite(start) or not math.isfinite(end) or length <= 0:
            return math.inf
        value = (
            self.fixed
            + self.potential_linear * length
            + self.pair * length * (start + end) / 2.0
            + self.routing * math.sqrt(length)
        )
        return value if math.isfinite(value) else math.inf

    def max_end(self, start: float, threshold: float, cap: float) -> float | None:
        if threshold < self.fixed:
            return None
        if self.cost(start, cap) <= threshold:
            return cap
        if self.linear == 0 and self.pair == 0 and self.routing == 0:
            return cap
        if self.routing == 0:
            target = self.potential(start) + threshold - self.fixed
            return min(cap, self.inverse_potential(target))

        low = start
        high = cap
        for _ in range(80):
            middle = (low + high) / 2.0
            if self.cost(start, middle) <= threshold:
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
class WorkloadProblem:
    constraints: ChunkConstraints
    stages: tuple[StageCost, ...]
    metadata: dict[str, Any] = field(default_factory=dict)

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

    def edge_cost(self, start: float, end: float) -> float:
        return max(stage.cost(start, end) for stage in self.stages)

    def active_stages(self, start: float, end: float, tolerance: float = 1e-9) -> list[str]:
        costs = [(stage.name, stage.cost(start, end)) for stage in self.stages]
        maximum = max(value for _, value in costs)
        scale = max(1.0, abs(maximum))
        return [name for name, value in costs if maximum - value <= tolerance * scale]

    def max_end(self, start: float, threshold: float, cap: float) -> float | None:
        upper = cap
        for stage in self.stages:
            stage_upper = stage.max_end(start, threshold, cap)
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
