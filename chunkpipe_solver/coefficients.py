from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from .errors import ConfigError


@dataclass(frozen=True)
class LayerCoefficients:
    dense_owner_linear: float
    moe_owner_linear: float
    moe_skip_linear: float
    owner_pair: float
    sparse_pair: float
    moe_routing_delta: float
    terms: dict[str, float]


def build_layer_coefficients(
    model: dict[str, Any],
    parallel: dict[str, Any],
    execution: dict[str, Any],
    workload: dict[str, Any],
) -> LayerCoefficients:
    h = _positive(model, "hidden_size")
    heads = _positive(model, "num_attention_heads")
    experts = _positive(model, "num_experts")
    dense_ffn = _positive(model, "ffn_hidden_size")
    moe_ffn = _positive(model, "moe_ffn_hidden_size")
    shared_ffn = _positive(model, "moe_shared_expert_intermediate_size")
    q_rank = _positive(model, "q_lora_rank")
    kv_rank = _positive(model, "kv_lora_rank")
    qk_dim = _positive(model, "qk_head_dim")
    rope_dim = _positive(model, "qk_pos_emb_head_dim")
    value_dim = _positive(model, "v_head_dim")
    index_heads = _positive(model, "dsa_indexer_n_heads")
    index_dim = _positive(model, "dsa_indexer_head_dim")
    topk = _positive(model, "dsa_indexer_topk")
    router_topk = _positive(model, "moe_router_topk")
    alignment = int(execution.get("dsa", {}).get("topk_alignment", 128))
    effective_topk = math.ceil(topk / alignment) * alignment

    mla_forward = 2 * (
        h * q_rank
        + q_rank * heads * (qk_dim + rope_dim)
        + h * (kv_rank + rope_dim)
        + heads * qk_dim * kv_rank
        + heads * value_dim * kv_rank
        + heads * value_dim * h
    )
    mla = 3 * mla_forward
    index_projection = 2 * (
        2 * q_rank * index_heads * index_dim
        + 2 * h * index_dim
        + 2 * h * index_heads
    )
    index_backward = 4 * topk * index_heads * index_dim
    owner_pair = 2 * index_heads * index_dim
    sparse_pair = 3.5 * 2 * max(heads, 128) * (kv_rank + rope_dim + kv_rank)
    sparse_linear = sparse_pair * effective_topk
    dense_mlp = 3 * 6 * h * dense_ffn
    router = 3 * 2 * h * experts
    routed = 3 * 6 * h * moe_ffn * router_topk
    shared = 3 * 6 * h * shared_ffn
    moe_mlp = router + routed + shared

    efficiencies = workload.get("analytic_efficiency_priors", {})
    if workload.get("objective_unit", "flops") == "flops":
        rho_index = rho_sparse = rho_gemm = 1.0
    else:
        rho_gemm = _efficiency(efficiencies, "gemm", 1.0)
        rho_index = _efficiency(efficiencies, "indexer", 1.0)
        rho_sparse = _efficiency(efficiencies, "sparse_attention", 1.0)
    base = mla / rho_gemm + sparse_linear / rho_sparse
    owner_extra = index_projection / rho_gemm + index_backward / rho_index
    delta = _routing_delta(model, parallel, workload, h, moe_ffn, router_topk) / rho_gemm
    return LayerCoefficients(
        dense_owner_linear=base + dense_mlp / rho_gemm + owner_extra,
        moe_owner_linear=base + moe_mlp / rho_gemm + owner_extra,
        moe_skip_linear=base + moe_mlp / rho_gemm,
        owner_pair=owner_pair / rho_index,
        sparse_pair=sparse_pair / rho_sparse,
        moe_routing_delta=delta,
        terms={
            "mla": mla / rho_gemm,
            "indexer_projection": index_projection / rho_gemm,
            "indexer_backward": index_backward / rho_index,
            "sparse_attention": sparse_linear / rho_sparse,
            "dense_mlp": dense_mlp / rho_gemm,
            "moe_mlp": moe_mlp / rho_gemm,
            "effective_topk": float(effective_topk),
        },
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
    return 3 * 3 * hidden * moe_ffn * c_g * math.sqrt(topk) * factor


def _positive(mapping: dict[str, Any], key: str) -> int:
    value = mapping.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ConfigError(f"model parameter {key} must be a positive integer")
    return value


def _efficiency(mapping: dict[str, Any], key: str, default: float) -> float:
    value = float(mapping.get(key, default))
    if not math.isfinite(value) or value <= 0:
        raise ConfigError(f"efficiency prior {key} must be finite and positive")
    return value
