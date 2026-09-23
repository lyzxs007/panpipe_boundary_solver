from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any, NamedTuple

from .errors import ConfigError, InfeasibleError


@dataclass(frozen=True)
class PassCost:
    """Interval cost of one pass (forward or backward) on one stage.

    ``cost(x, y) = fixed + (linear + pair/2)(y-x) + pair (y-x)(x+y)/2
    + length_square (y-x)^2 + routing sqrt(y-x)``.
    With nonnegative coefficients it increases in ``y`` and decreases in ``x``.
    """

    fixed: float
    linear: float
    pair: float
    routing: float = 0.0
    length_square: float = 0.0

    @property
    def potential_linear(self) -> float:
        return self.linear + self.pair / 2.0

    def potential(self, position: float) -> float:
        return self.potential_linear * position + self.pair * position * position / 2.0

    @property
    def is_zero(self) -> bool:
        return (
            self.fixed == 0 and self.linear == 0 and self.pair == 0
            and self.routing == 0 and self.length_square == 0
        )

    def cost(self, start: float, end: float) -> float:
        length = end - start
        if not math.isfinite(start) or not math.isfinite(end) or length <= 0:
            return math.inf
        value = (
            self.fixed
            + (self.linear + self.pair / 2.0) * length
            + self.pair * length * (start + end) / 2.0
            + self.length_square * length * length
            + self.routing * math.sqrt(length)
        )
        return value if math.isfinite(value) else math.inf

    def max_end(self, start: float, threshold: float, cap: float) -> float | None:
        if threshold < self.fixed:
            return None
        if self.cost(start, cap) <= threshold:
            return cap
        if self.linear == 0 and self.pair == 0 and self.routing == 0 and self.length_square == 0:
            return cap
        if self.routing == 0:
            # cost(start, start + s) - fixed = a s^2 + b s, solved for s without cancellation.
            a = self.pair / 2.0 + self.length_square
            b = self.potential_linear + self.pair * start
            budget = threshold - self.fixed
            if a == 0:
                length = budget / b
            else:
                length = 2.0 * budget / (b + math.sqrt(b * b + 4.0 * a * budget))
            return min(cap, start + length)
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
class StageCost:
    """Per-stage chunk cost.

    ``fixed``/``linear``/``pair``/``routing`` are forward+backward totals; the
    ``forward_*`` terms are the forward part of each total. The backward pass is
    the difference; a recomputed chunk runs the forward pass again inside its
    backward pass.
    """

    name: str
    fixed: float
    linear: float
    pair: float
    routing: float = 0.0
    forward_linear: float = 0.0
    forward_pair: float = 0.0
    forward_routing: float = 0.0
    forward_fixed: float = 0.0
    length_square: float = 0.0
    forward_length_square: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in (
            "fixed", "linear", "pair", "routing", "length_square",
            "forward_fixed", "forward_linear", "forward_pair", "forward_routing",
            "forward_length_square",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ConfigError(f"stage {self.name}: {name} must be finite and nonnegative")
        for name in ("fixed", "linear", "pair", "routing", "length_square"):
            if getattr(self, f"forward_{name}") > getattr(self, name):
                raise ConfigError(
                    f"stage {self.name}: forward_{name} exceeds the forward+backward total {name}"
                )

    @cached_property
    def _passes(self) -> tuple[PassCost, PassCost, PassCost, PassCost]:
        total = PassCost(self.fixed, self.linear, self.pair, self.routing, self.length_square)
        forward = PassCost(
            self.forward_fixed, self.forward_linear, self.forward_pair,
            self.forward_routing, self.forward_length_square,
        )
        backward = PassCost(
            self.fixed - self.forward_fixed,
            self.linear - self.forward_linear,
            self.pair - self.forward_pair,
            self.routing - self.forward_routing,
            self.length_square - self.forward_length_square,
        )
        recomputed_total = PassCost(
            self.fixed + self.forward_fixed,
            self.linear + self.forward_linear,
            self.pair + self.forward_pair,
            self.routing + self.forward_routing,
            self.length_square + self.forward_length_square,
        )
        return forward, backward, total, recomputed_total

    def forward_pass(self) -> PassCost:
        return self._passes[0]

    def backward_pass(self, recompute: bool = False) -> PassCost:
        return self._passes[2] if recompute else self._passes[1]

    def total_pass(self, recompute: bool = False) -> PassCost:
        return self._passes[3] if recompute else self._passes[2]

    def cost(self, start: float, end: float, recompute: bool = False) -> float:
        return self.total_pass(recompute).cost(start, end)

    def pass_costs(self, start: float, end: float, recompute: bool = False) -> tuple[float, float]:
        return self.forward_pass().cost(start, end), self.backward_pass(recompute).cost(start, end)


class PassLimits(NamedTuple):
    """Upper limits on every chunk's forward and backward cost."""

    forward: float
    backward: float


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
    """Boundary problem with objective ``max_{p,i} F_{p,i} + max_{p,i} B_{p,i}``.

    ``F_{p,i}`` and ``B_{p,i}`` are the forward and backward costs of chunk ``i``
    on stage ``p``.
    """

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

    def is_recomputed(self, index: int) -> bool:
        return self._recompute(index)

    def pass_costs(self, start: float, end: float, index: int | None = None) -> tuple[float, float]:
        """Largest forward and largest backward cost of the chunk over all stages."""
        recompute = self._recompute(index)
        forward = backward = -math.inf
        for stage in self.stages:
            f, b = stage.pass_costs(start, end, recompute)
            forward = max(forward, f)
            backward = max(backward, b)
        return forward, backward

    def within_limits(
        self, start: float, end: float, limits: PassLimits, index: int | None = None
    ) -> bool:
        recompute = self._recompute(index)
        for stage in self.stages:
            if stage.forward_pass().cost(start, end) > limits.forward:
                return False
            if stage.backward_pass(recompute).cost(start, end) > limits.backward:
                return False
        return True

    def pass_max_end(
        self, start: float, limits: PassLimits, cap: float, index: int | None = None
    ) -> float | None:
        recompute = self._recompute(index)
        upper = cap
        for stage in self.stages:
            for cost, limit in (
                (stage.forward_pass(), limits.forward),
                (stage.backward_pass(recompute), limits.backward),
            ):
                stage_upper = cost.max_end(start, limit, cap)
                if stage_upper is None:
                    return None
                upper = min(upper, stage_upper)
        return upper

    def pass_maxima(self, boundaries: tuple[float, ...] | list[float]) -> tuple[float, float]:
        """``(max_{p,i} F_{p,i}, max_{p,i} B_{p,i})`` of a boundary vector."""
        forward = backward = -math.inf
        for index, (start, end) in enumerate(zip(boundaries, boundaries[1:])):
            f, b = self.pass_costs(start, end, index)
            forward = max(forward, f)
            backward = max(backward, b)
        return forward, backward

    def objective(self, boundaries: tuple[float, ...] | list[float]) -> float:
        forward, backward = self.pass_maxima(boundaries)
        return forward + backward

    def pass_lower_bounds(self) -> tuple[float, float]:
        """Averaging lower bounds on ``max F`` and ``max B`` for any boundary vector."""
        c = self.constraints
        mean_length = c.sequence_length / c.chunk_count

        def bound(cost: PassCost) -> float:
            # Mean chunk cost; sum of s_i^2 is at least L^2 / N.
            return (
                cost.fixed
                + cost.potential(c.sequence_length) / c.chunk_count
                + cost.length_square * mean_length * mean_length
            )

        forward = max(bound(stage.forward_pass()) for stage in self.stages)
        backward = max(bound(stage.backward_pass()) for stage in self.stages)
        return forward, backward

    def forward_is_zero(self) -> bool:
        return all(stage.forward_pass().is_zero for stage in self.stages)

    def backward_is_zero(self) -> bool:
        if self.recompute is not None and self.recompute.keep_activations_chunks < self.constraints.chunk_count:
            return all(stage.backward_pass(True).is_zero for stage in self.stages)
        return all(stage.backward_pass().is_zero for stage in self.stages)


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
