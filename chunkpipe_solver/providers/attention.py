from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable

from ..errors import ConfigError


@dataclass(frozen=True)
class AttentionContext:
    """Normalized model context passed to one attention capability provider."""

    model: dict[str, Any]
    parallel: dict[str, Any]
    execution: dict[str, Any]
    workload: dict[str, Any]
    hidden_size: int
    heads: int
    query_groups: int
    q_lora_rank: int
    kv_lora_rank: int
    qk_head_dim: int
    rope_dim: int
    value_dim: int
    index_heads: int
    index_dim: int
    index_topk: int
    topk_alignment: int


@dataclass(frozen=True)
class AttentionTerms:
    projection_linear: float = 0.0
    index_projection: float = 0.0
    index_backward: float = 0.0
    owner_pair: float = 0.0
    sparse_linear: float = 0.0
    core_pair: float = 0.0
    # Forward part of each merged term above; the backward part is the
    # difference. ``owner_pair`` (Indexer scores) is forward-only and
    # ``index_backward`` is backward-only, so neither has a separate field.
    projection_linear_forward: float = 0.0
    index_projection_forward: float = 0.0
    sparse_linear_forward: float = 0.0
    core_pair_forward: float = 0.0
    metadata: dict[str, Any] | None = None


Provider = Callable[[AttentionContext], AttentionTerms]
_PROJECTION_PROVIDERS: dict[str, Provider] = {}
_CORE_PROVIDERS: dict[str, Provider] = {}
_INDEXER_PROVIDERS: dict[str, Provider] = {}


def register_attention_projection(name: str, provider: Provider) -> None:
    _register(_PROJECTION_PROVIDERS, name, provider, "projection")


def register_attention_core(name: str, provider: Provider) -> None:
    _register(_CORE_PROVIDERS, name, provider, "core")


def register_attention_indexer(name: str, provider: Provider) -> None:
    _register(_INDEXER_PROVIDERS, name, provider, "indexer")


def resolve_attention_terms(
    model: dict[str, Any],
    parallel: dict[str, Any],
    execution: dict[str, Any],
    workload: dict[str, Any],
    architecture: dict[str, Any] | None = None,
) -> tuple[AttentionTerms, dict[str, str]]:
    context = _context(model, parallel, execution, workload)
    attention = (architecture or {}).get("attention", {})
    if not isinstance(attention, dict):
        raise ConfigError("architecture.attention must be a mapping")
    projection = str(attention.get("projection") or _infer_projection(model))
    core = str(attention.get("core") or _infer_core(model))
    indexer = str(attention.get("indexer") or _infer_indexer(model))
    projection_terms = _lookup(_PROJECTION_PROVIDERS, projection, "projection", model)
    core_terms = _lookup(_CORE_PROVIDERS, core, "core", model)
    indexer_terms = _lookup(_INDEXER_PROVIDERS, indexer, "indexer", model)
    return _combine(
        projection_terms(context), core_terms(context), indexer_terms(context)
    ), {"projection": projection, "core": core, "indexer": indexer}


def _context(
    model: dict[str, Any], parallel: dict[str, Any], execution: dict[str, Any], workload: dict[str, Any]
) -> AttentionContext:
    return AttentionContext(
        model=model,
        parallel=parallel,
        execution=execution,
        workload=workload,
        hidden_size=_integer(model, "hidden_size"),
        heads=_integer(model, "num_attention_heads"),
        query_groups=_integer(model, "num_query_groups", model.get("num_attention_heads", 0)),
        q_lora_rank=_integer(model, "q_lora_rank"),
        kv_lora_rank=_integer(model, "kv_lora_rank"),
        qk_head_dim=_integer(model, "qk_head_dim"),
        rope_dim=_integer(model, "qk_pos_emb_head_dim"),
        value_dim=_integer(model, "v_head_dim"),
        index_heads=_integer(model, "dsa_indexer_n_heads"),
        index_dim=_integer(model, "dsa_indexer_head_dim"),
        index_topk=_integer(model, "dsa_indexer_topk"),
        topk_alignment=int(execution.get("dsa", {}).get("topk_alignment", 128)),
    )


def _mla(ctx: AttentionContext) -> AttentionTerms:
    _require_positive_context(ctx, "MLA", "q_lora_rank", "kv_lora_rank", "qk_head_dim", "rope_dim", "value_dim")
    forward = 2 * (
        ctx.hidden_size * ctx.q_lora_rank
        + ctx.q_lora_rank * ctx.heads * (ctx.qk_head_dim + ctx.rope_dim)
        + ctx.hidden_size * (ctx.kv_lora_rank + ctx.rope_dim)
        + ctx.heads * ctx.qk_head_dim * ctx.kv_lora_rank
        + ctx.heads * ctx.value_dim * ctx.kv_lora_rank
        + ctx.heads * ctx.value_dim * ctx.hidden_size
    )
    return AttentionTerms(
        projection_linear=3 * forward,
        projection_linear_forward=forward,
        metadata={"mla": float(3 * forward), "mla_forward": float(forward)},
    )


def _mha(ctx: AttentionContext) -> AttentionTerms:
    _require_positive_context(ctx, "MHA", "qk_head_dim", "value_dim")
    q = ctx.heads * ctx.qk_head_dim
    k = ctx.heads * ctx.qk_head_dim
    v = ctx.heads * ctx.value_dim
    forward = 2 * ctx.hidden_size * (q + k + v)
    projection = 3 * forward
    return AttentionTerms(
        projection_linear=projection,
        projection_linear_forward=forward,
        metadata={"mha": float(projection), "mha_forward": float(forward)},
    )


def _gqa(ctx: AttentionContext) -> AttentionTerms:
    _require_positive_context(ctx, "GQA", "qk_head_dim", "value_dim")
    groups = ctx.query_groups or ctx.heads
    q = ctx.heads * ctx.qk_head_dim
    k = groups * ctx.qk_head_dim
    v = groups * ctx.value_dim
    forward = 2 * ctx.hidden_size * (q + k + v)
    projection = 3 * forward
    return AttentionTerms(
        projection_linear=projection,
        projection_linear_forward=forward,
        metadata={"gqa": float(projection), "gqa_forward": float(forward)},
    )


def _dense(ctx: AttentionContext) -> AttentionTerms:
    _require_positive_context(ctx, "dense attention", "qk_head_dim", "value_dim")
    # Forward attention core is two GEMMs per query: score (QK^T, 2*qk_head_dim)
    # and context (PV, 2*value_dim). The merged ``core_pair`` charges fwd+bwd.
    forward_pair = 2 * ctx.heads * (ctx.qk_head_dim + ctx.value_dim)
    pair = 3.5 * forward_pair
    return AttentionTerms(
        core_pair=pair,
        core_pair_forward=forward_pair,
        metadata={"dense_attention_pair": float(pair), "dense_attention_pair_forward": float(forward_pair)},
    )


def _sparse_topk(ctx: AttentionContext) -> AttentionTerms:
    _require_positive_context(ctx, "sparse top-k attention", "index_topk")
    if ctx.topk_alignment <= 0:
        raise ConfigError("attention topk_alignment must be positive")
    if ctx.kv_lora_rank > 0:
        _require_positive_context(ctx, "latent sparse top-k attention", "rope_dim")
        key_value_width = 2 * ctx.kv_lora_rank + ctx.rope_dim
    else:
        _require_positive_context(ctx, "head-based sparse top-k attention", "qk_head_dim", "value_dim")
        key_value_width = ctx.query_groups * (ctx.qk_head_dim + ctx.value_dim)
    # Forward per selected KV is score + context, two GEMMs of ``key_value_width``.
    forward_pair = 2 * max(ctx.heads, 128) * key_value_width
    sparse_pair = 3.5 * forward_pair
    effective_topk = math.ceil(ctx.index_topk / ctx.topk_alignment) * ctx.topk_alignment
    return AttentionTerms(
        sparse_linear=sparse_pair * effective_topk,
        sparse_linear_forward=forward_pair * effective_topk,
        metadata={
            "sparse_attention": float(sparse_pair * effective_topk),
            "sparse_attention_forward": float(forward_pair * effective_topk),
            "effective_topk": float(effective_topk),
        },
    )


def _dsa_indexer(ctx: AttentionContext) -> AttentionTerms:
    _require_positive_context(ctx, "DSA Indexer", "q_lora_rank", "index_heads", "index_dim", "index_topk")
    projection_forward = (
        2 * ctx.q_lora_rank * ctx.index_heads * ctx.index_dim
        + 2 * ctx.hidden_size * ctx.index_dim
        + 2 * ctx.hidden_size * ctx.index_heads
    )
    projection = 2 * projection_forward
    backward = 4 * ctx.index_topk * ctx.index_heads * ctx.index_dim
    owner_pair = 2 * ctx.index_heads * ctx.index_dim
    return AttentionTerms(
        index_projection=projection,
        index_projection_forward=projection_forward,
        index_backward=backward,
        owner_pair=owner_pair,
        metadata={"indexer_projection": float(projection), "indexer_backward": float(backward)},
    )


def _combine(*terms: AttentionTerms) -> AttentionTerms:
    metadata: dict[str, Any] = {}
    for term in terms:
        metadata.update(term.metadata or {})
    return AttentionTerms(
        projection_linear=sum(term.projection_linear for term in terms),
        index_projection=sum(term.index_projection for term in terms),
        index_backward=sum(term.index_backward for term in terms),
        owner_pair=sum(term.owner_pair for term in terms),
        sparse_linear=sum(term.sparse_linear for term in terms),
        core_pair=sum(term.core_pair for term in terms),
        projection_linear_forward=sum(term.projection_linear_forward for term in terms),
        index_projection_forward=sum(term.index_projection_forward for term in terms),
        sparse_linear_forward=sum(term.sparse_linear_forward for term in terms),
        core_pair_forward=sum(term.core_pair_forward for term in terms),
        metadata=metadata,
    )


def _infer_projection(model: dict[str, Any]) -> str:
    if model.get("multi_latent_attention", False) or "q_lora_rank" in model:
        return "mla"
    if int(model.get("num_query_groups", model.get("num_attention_heads", 0))) != int(
        model.get("num_attention_heads", 0)
    ):
        return "gqa"
    return "mha"


def _infer_core(model: dict[str, Any]) -> str:
    return "sparse_topk" if model.get("experimental_attention_variant") == "dsa" else "dense"


def _infer_indexer(model: dict[str, Any]) -> str:
    return "dsa_indexer" if "dsa_indexer_topk" in model else "none"


def _register(registry: dict[str, Provider], name: str, provider: Provider, kind: str) -> None:
    if not name:
        raise ValueError(f"attention {kind} provider name cannot be empty")
    registry[name] = provider


def _lookup(registry: dict[str, Provider], name: str, kind: str, model: dict[str, Any]) -> Provider:
    try:
        return registry[name]
    except KeyError as error:
        family = model.get("model_type", model.get("family", "unknown"))
        choices = ", ".join(sorted(registry))
        raise ConfigError(
            f"no {kind} attention provider {name!r} for model family {family!r}; "
            f"registered providers: {choices or 'none'}"
        ) from error


def _integer(model: dict[str, Any], key: str, default: Any = 0) -> int:
    value = model.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ConfigError(f"model parameter {key} must be a nonnegative integer")
    return value


def _require_positive_context(ctx: AttentionContext, label: str, *names: str) -> None:
    for name in names:
        if getattr(ctx, name) <= 0:
            raise ConfigError(f"{label} provider requires positive model parameter {name}")


register_attention_projection("mla", _mla)
register_attention_projection("mha", _mha)
register_attention_projection("gqa", _gqa)
register_attention_core("dense", _dense)
register_attention_core("sparse_topk", _sparse_topk)
register_attention_core("dsa_sparse", _sparse_topk)
register_attention_indexer("dsa_indexer", _dsa_indexer)
register_attention_indexer("dense_prefix", _dsa_indexer)
register_attention_indexer("none", lambda _ctx: AttentionTerms())
