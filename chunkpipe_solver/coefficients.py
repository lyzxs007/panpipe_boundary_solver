from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from .errors import ConfigError
from .providers.attention import resolve_attention_terms


@dataclass(frozen=True)
class LayerCoefficients:
    dense_linear: float
    dense_owner_linear: float
    moe_owner_linear: float
    moe_skip_linear: float
    owner_pair: float
    core_pair: float
    moe_routing_delta: float
    terms: dict[str, float]
    attention_capabilities: dict[str, str]
    # Forward-only companions of the merged (forward+backward) terms above.
    dense_linear_forward: float = 0.0
    dense_owner_linear_forward: float = 0.0
    moe_owner_linear_forward: float = 0.0
    moe_skip_linear_forward: float = 0.0
    owner_pair_forward: float = 0.0
    core_pair_forward: float = 0.0
    moe_routing_delta_forward: float = 0.0


def build_layer_coefficients(
    model: dict[str, Any],
    parallel: dict[str, Any],
    execution: dict[str, Any],
    workload: dict[str, Any],
    architecture: dict[str, Any] | None = None,
) -> LayerCoefficients:
    """Build one set of per-layer coefficients from composable capabilities."""
    hidden = _positive(model, "hidden_size")
    experts = _nonnegative(model, "num_experts", 0)
    dense_ffn = _positive(model, "ffn_hidden_size")
    moe_ffn = _nonnegative(model, "moe_ffn_hidden_size", 0)
    shared_ffn = _nonnegative(model, "moe_shared_expert_intermediate_size", 0)
    router_topk = _nonnegative(model, "moe_router_topk", 0)
    attention, capabilities = resolve_attention_terms(
        model, parallel, execution, workload, architecture
    )

    efficiencies = workload.get("analytic_efficiency_priors", {})
    if workload.get("objective_unit", "flops") == "flops":
        rho_index = rho_core = rho_gemm = 1.0
    else:
        rho_gemm = _efficiency(efficiencies, "gemm", 1.0)
        rho_index = _efficiency(efficiencies, "indexer", 1.0)
        rho_core = _efficiency(efficiencies, "sparse_attention", 1.0)

    projection = attention.projection_linear / rho_gemm
    core_linear = attention.sparse_linear / rho_core
    core_pair = attention.core_pair / rho_core
    base = projection + core_linear
    owner_extra = (
        attention.index_projection / rho_gemm
        + attention.index_backward / rho_index
    )
    owner_pair = attention.owner_pair / rho_index

    # Forward part of each merged term: the forward-pass cost, also what
    # recomputation re-runs.
    projection_forward = attention.projection_linear_forward / rho_gemm
    core_linear_forward = attention.sparse_linear_forward / rho_core
    core_pair_forward = attention.core_pair_forward / rho_core
    base_forward = projection_forward + core_linear_forward
    # ``owner_pair`` is forward-only; ``index_backward`` has no forward part.
    owner_extra_forward = attention.index_projection_forward / rho_gemm
    owner_pair_forward = attention.owner_pair / rho_index

    dense_mlp = 3 * 6 * hidden * dense_ffn
    router = 3 * 2 * hidden * experts
    routed = 3 * 6 * hidden * moe_ffn * router_topk
    shared = 3 * 6 * hidden * shared_ffn
    moe_mlp = router + routed + shared
    delta = _routing_delta(model, parallel, workload, hidden, moe_ffn, router_topk) / rho_gemm

    # The merged GEMM terms carry the standard fwd 1 + bwd 2 multiplier, so the
    # forward pass is the bare ``2*M*N*K`` GEMM count (up/gate/down = 6*H*F).
    dense_mlp_forward = 6 * hidden * dense_ffn
    router_forward = 2 * hidden * experts
    routed_forward = 6 * hidden * moe_ffn * router_topk
    shared_forward = 6 * hidden * shared_ffn
    moe_mlp_forward = router_forward + routed_forward + shared_forward
    # The routing-fluctuation delta is charged like the MoE GEMMs it models.
    delta_forward = delta / 3.0

    terms = {
        key: float(value)
        for key, value in (attention.metadata or {}).items()
        if isinstance(value, (int, float))
    }
    terms.update({
        "dense_mlp": dense_mlp / rho_gemm,
        "moe_mlp": moe_mlp / rho_gemm,
        "dense_mlp_forward": dense_mlp_forward / rho_gemm,
        "moe_mlp_forward": moe_mlp_forward / rho_gemm,
    })
    if "effective_topk" not in terms:
        terms["effective_topk"] = 0.0

    return LayerCoefficients(
        dense_linear=base + dense_mlp / rho_gemm,
        dense_owner_linear=base + dense_mlp / rho_gemm + owner_extra,
        moe_owner_linear=base + moe_mlp / rho_gemm + owner_extra,
        moe_skip_linear=base + moe_mlp / rho_gemm,
        owner_pair=owner_pair,
        core_pair=core_pair,
        moe_routing_delta=delta,
        dense_linear_forward=base_forward + dense_mlp_forward / rho_gemm,
        dense_owner_linear_forward=base_forward + dense_mlp_forward / rho_gemm + owner_extra_forward,
        moe_owner_linear_forward=base_forward + moe_mlp_forward / rho_gemm + owner_extra_forward,
        moe_skip_linear_forward=base_forward + moe_mlp_forward / rho_gemm,
        owner_pair_forward=owner_pair_forward,
        core_pair_forward=core_pair_forward,
        moe_routing_delta_forward=delta_forward,
        terms=terms,
        attention_capabilities=capabilities,
    )


def _routing_delta(
    model: dict[str, Any], parallel: dict[str, Any], workload: dict[str, Any],
    hidden: int, moe_ffn: int, topk: int,
) -> float:
    routing = workload.get("moe_routing", {}).get("sampling_fluctuation", {})
    mode = routing.get("mode", "disabled")
    if mode == "disabled":
        return 0.0
    groups = int(parallel.get("expert_parallel", 1))
    if groups <= 1:
        return 0.0
    share = 1.0 / groups
    sigma = math.sqrt(share * (1.0 - share))
    if mode == "gaussian_expected_max":
        c_g = math.sqrt(2.0 * math.log(groups)) * sigma
    elif mode == "analytical_multinomial_bound":
        confidence = float(routing.get("confidence", 0.99))
        if not 0 < confidence < 1:
            raise ConfigError("sampling fluctuation confidence must lie in (0, 1)")
        c_g = math.sqrt(2.0 * math.log(groups / (1.0 - confidence))) * sigma
    else:
        raise ConfigError(f"unsupported routing fluctuation mode: {mode!r}")
    factor = float(routing.get("correlation_factor", 1.0))
    # The forward pass of each token-expert pair is 2(g+1)·h·d_moe (gate/up/down
    # three projections × multiply-add 2); times the fwd 1 + bwd 2 factor of 3
    # this gives 3·6·h·d_moe, so the coefficient here is 3 * 6, not 3 * 3.
    return 3 * 6 * hidden * moe_ffn * c_g * math.sqrt(topk) * factor


def _positive(mapping: dict[str, Any], key: str) -> int:
    value = mapping.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ConfigError(f"model parameter {key} must be a positive integer")
    return value


def _nonnegative(mapping: dict[str, Any], key: str, default: int) -> int:
    value = mapping.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ConfigError(f"model parameter {key} must be a nonnegative integer")
    return value


def _efficiency(mapping: dict[str, Any], key: str, default: float) -> float:
    value = float(mapping.get(key, default))
    if not math.isfinite(value) or value <= 0:
        raise ConfigError(f"efficiency prior {key} must be finite and positive")
    return value
