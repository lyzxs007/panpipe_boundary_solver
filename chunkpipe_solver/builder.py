from __future__ import annotations

import math
from typing import Any

from .adapters import create_model_adapter
from .coefficients import LayerCoefficients, build_layer_coefficients
from .config import InputConfig
from .domain import ChunkConstraints, StageCost, WorkloadProblem
from .errors import ConfigError


_PREDECLARED_SOURCES = {"predeclared", "predeclared_override"}


def build_static_problem(config: InputConfig) -> WorkloadProblem:
    training = config.section("training")
    parallel = config.section("parallel")
    workload = config.section("workload_model")
    chunking = config.section("chunking")
    execution = config.raw.get("execution_semantics", {})
    if not isinstance(execution, dict):
        raise ConfigError("execution_semantics must be a mapping")

    if training.get("phase") != "pretrain":
        raise ConfigError("the current analytic model supports training.phase: pretrain only")
    if training.get("activation_recomputation", False):
        raise ConfigError("activation recomputation is outside the workload model")
    objective_unit = str(workload.get("objective_unit", "flops"))
    if objective_unit not in {"flops", "equivalent_flops"}:
        raise ConfigError("workload_model.objective_unit must be flops or equivalent_flops")

    coefficient_source = str(
        workload.get("accounting", {}).get("coefficient_source", "static_graph")
    )
    model: dict[str, Any] = {}
    layer_terms: dict[str, float] = {}
    capabilities: dict[str, str] = {}
    adapter = None
    if coefficient_source == "static_graph":
        model_section = config.section("model")
        loader = model_section.get("loader")
        if not isinstance(loader, str) or not loader:
            raise ConfigError(
                "static_graph requires model.loader and a registered model adapter"
            )
        adapter = create_model_adapter(loader)
        model = adapter.load_model(config)
        boundaries = _pipeline_boundaries(parallel, int(model["num_layers"]))
        adapter.validate_partition(boundaries, model)
        architecture = config.raw.get("architecture", {})
        if not isinstance(architecture, dict):
            raise ConfigError("architecture must be a mapping")
        coefficients = build_layer_coefficients(
            model, parallel, execution, workload, architecture
        )
        stages = _build_stages(boundaries, model, coefficients, adapter, workload, parallel)
        layer_terms = coefficients.terms
        capabilities = coefficients.attention_capabilities
    elif coefficient_source in _PREDECLARED_SOURCES:
        stages = _override_stages(workload, coefficient_source)
        pp = int(parallel.get("pipeline_parallel", len(stages)))
        if len(stages) != pp:
            raise ConfigError("coefficient override stage count must equal pipeline_parallel")
        boundaries = _optional_pipeline_boundaries(parallel, pp)
    else:
        raise ConfigError(f"unsupported coefficient source: {coefficient_source!r}")

    constraints = _constraints(chunking, training, model, parallel)
    metadata: dict[str, Any] = {
        "model_source": model.get("_source_path"),
        "objective_unit": objective_unit,
        "coefficient_source": coefficient_source,
        "layer_terms": layer_terms,
    }
    if boundaries is not None:
        metadata["pipeline_decoder_boundaries"] = boundaries
    if capabilities:
        metadata["attention_capabilities"] = capabilities
    problem = WorkloadProblem(
        constraints=constraints,
        stages=tuple(stages),
        metadata=metadata,
    )
    problem.validate()
    return problem


def _pipeline_boundaries(parallel: dict[str, Any], layers: int) -> list[int]:
    partition = parallel.get("pipeline_partition", {})
    mode = partition.get("mode", "explicit")
    pp = int(parallel.get("pipeline_parallel", 1))
    if mode == "explicit":
        values = partition.get("decoder_layer_boundaries")
        if not isinstance(values, list) or any(not isinstance(value, int) for value in values):
            raise ConfigError("explicit pipeline partition requires integer decoder_layer_boundaries")
        boundaries = list(values)
    elif mode == "uniform":
        if layers % pp:
            raise ConfigError("uniform pipeline partition requires num_layers divisible by PP")
        boundaries = [index * layers // pp for index in range(pp + 1)]
    else:
        raise ConfigError(f"unsupported pipeline partition mode: {mode!r}")
    if len(boundaries) != pp + 1:
        raise ConfigError("decoder layer boundary count must equal pipeline_parallel + 1")
    return boundaries


def _optional_pipeline_boundaries(
    parallel: dict[str, Any], pp: int
) -> list[int] | None:
    partition = parallel.get("pipeline_partition")
    if partition is None:
        return None
    if not isinstance(partition, dict):
        raise ConfigError("parallel.pipeline_partition must be a mapping")
    mode = partition.get("mode", "explicit")
    if mode != "explicit":
        raise ConfigError(
            "framework-independent coefficient input requires explicit pipeline metadata"
        )
    values = partition.get("decoder_layer_boundaries")
    if not isinstance(values, list) or any(not isinstance(value, int) for value in values):
        raise ConfigError("explicit pipeline partition requires integer decoder_layer_boundaries")
    if len(values) != pp + 1 or any(left >= right for left, right in zip(values, values[1:])):
        raise ConfigError("pipeline decoder metadata must contain strictly increasing PP boundaries")
    return list(values)


def _build_stages(
    boundaries: list[int], model: dict[str, Any], coefficients: LayerCoefficients,
    adapter: Any, workload: dict[str, Any], parallel: dict[str, Any],
) -> list[StageCost]:
    moe_pattern = _moe_pattern(model)
    routing = workload.get("moe_routing", {})
    skew = routing.get("systematic_skew", {})
    if skew.get("mode", "uniform") != "uniform":
        raise ConfigError("static builder currently supports uniform systematic MoE skew only")
    fixed_mode = workload.get("accounting", {}).get("per_chunk_fixed_cost", {}).get("mode", "zero")
    if fixed_mode != "zero":
        raise ConfigError("runtime fixed costs are forbidden; use per_chunk_fixed_cost.mode: zero")
    stages: list[StageCost] = []
    for stage_index, (start, end) in enumerate(zip(boundaries, boundaries[1:])):
        linear = pair = routing_delta = 0.0
        owners = moe_layers = 0
        has_indexer = coefficients.attention_capabilities.get("indexer") != "none"
        for layer in range(start, end):
            owner = adapter.indexer_owner(layer, model) if has_indexer else False
            is_moe = moe_pattern[layer]
            owners += int(owner)
            moe_layers += int(is_moe)
            if is_moe:
                linear += coefficients.moe_owner_linear if owner else coefficients.moe_skip_linear
                routing_delta += coefficients.moe_routing_delta
            else:
                if has_indexer and not owner:
                    raise ConfigError("dense DSA layer without an IndexShare owner is unsupported")
                linear += coefficients.dense_owner_linear if owner else coefficients.dense_linear
            pair += coefficients.core_pair
            if owner:
                pair += coefficients.owner_pair
        stages.append(StageCost(
            name=f"stage_{stage_index}", fixed=0.0, linear=linear, pair=pair,
            routing=routing_delta,
            metadata={"decoder_range": [start, end], "indexer_layers": owners, "moe_layers": moe_layers},
        ))
    _add_stage_modules(stages, model, workload, parallel, coefficients)
    return stages


def _moe_pattern(model: dict[str, Any]) -> list[bool]:
    layers = int(model["num_layers"])
    if int(model.get("num_experts", 0)) <= 0:
        return [False] * layers
    pattern = model.get("moe_layer_freq")
    if isinstance(pattern, list):
        if len(pattern) != layers:
            raise ConfigError("moe_layer_freq list length must equal num_layers")
        return [bool(value) for value in pattern]
    if isinstance(pattern, str) and pattern.startswith("${"):
        dense = int(model.get("first_k_dense_replace", 3))
        return [index >= dense for index in range(layers)]
    if isinstance(pattern, int):
        dense = int(model.get("first_k_dense_replace", 0))
        return [pattern > 0 and index >= dense for index in range(layers)]
    dense = int(model.get("first_k_dense_replace", 3))
    return [index >= dense for index in range(layers)]


def _add_stage_modules(
    stages: list[StageCost], model: dict[str, Any], workload: dict[str, Any],
    parallel: dict[str, Any], coefficients: LayerCoefficients,
) -> None:
    accounting = workload.get("accounting", {})
    placement = parallel.get("pipeline_partition", {}).get("module_placement", {})
    if not isinstance(placement, dict):
        raise ConfigError("pipeline_partition.module_placement must be a mapping")
    extras: dict[int, float] = {}
    if accounting.get("include_output_logits", False):
        stage_index = int(placement.get("output_logits_stage", len(stages) - 1))
        vocab = _padded_vocab(model)
        extras[stage_index] = extras.get(stage_index, 0.0) + (
            6 * int(model["hidden_size"]) * vocab * (int(model.get("mtp_num_layers", 0)) + 1)
        )
    if accounting.get("include_mtp", False):
        stage_index = int(placement.get("mtp_stage", len(stages) - 1))
        mtp_layers = int(model.get("mtp_num_layers", 0))
        extras[stage_index] = extras.get(stage_index, 0.0) + (
            mtp_layers * (coefficients.moe_owner_linear + 12 * int(model["hidden_size"]) ** 2)
        )
    for stage_index, extra in extras.items():
        if not 0 <= stage_index < len(stages):
            raise ConfigError("module placement stage index is outside pipeline_parallel")
        old = stages[stage_index]
        stages[stage_index] = StageCost(
            name=old.name, fixed=old.fixed, linear=old.linear + extra, pair=old.pair,
            routing=old.routing, metadata={**old.metadata, "stage_module_linear": extra},
        )


def _padded_vocab(model: dict[str, Any]) -> int:
    vocab = int(model["vocab_size_in_config_file"])
    padding = model.get("padded_vocab", {})
    divisor = int(padding.get("make_vocab_size_divisible_by", 128))
    tp = int(model.get("tensor_parallel_for_vocab", 8))
    multiple = divisor * tp
    return ((vocab + multiple - 1) // multiple) * multiple


def _override_stages(workload: dict[str, Any], source: str) -> list[StageCost]:
    values = workload.get("coefficient_overrides", {}).get("stages")
    if not isinstance(values, list) or not values:
        raise ConfigError("predeclared coefficients require coefficient_overrides.stages")
    result: list[StageCost] = []
    for index, value in enumerate(values):
        if not isinstance(value, dict):
            raise ConfigError("each coefficient override stage must be a mapping")
        result.append(StageCost(
            name=str(value.get("name", f"stage_{index}")), fixed=float(value.get("fixed", 0)),
            linear=float(value["linear"]), pair=float(value["pair"]),
            routing=float(value.get("routing", 0)), metadata={"source": source},
        ))
    return result


def _constraints(
    chunking: dict[str, Any], training: dict[str, Any], model: dict[str, Any], parallel: dict[str, Any],
) -> ChunkConstraints:
    count = chunking.get("chunk_count", {})
    if count.get("mode") != "fixed":
        raise ConfigError("v1 supports fixed chunk_count only")
    rules = chunking.get("constraints", {})
    minimum = rules.get("min_chunk_tokens", {})
    if minimum.get("mode") == "derive_grouped_gemm":
        if "num_experts" not in model or "moe_router_topk" not in model:
            raise ConfigError(
                "derive_grouped_gemm requires model num_experts and moe_router_topk; "
                "use an explicit min_chunk_tokens for framework-independent input"
            )
        experts = int(model["num_experts"])
        topk = int(model["moe_router_topk"])
        tile = int(minimum.get("tile_size", 128))
        min_tokens = math.ceil(experts * tile / topk)
        fallback = int(minimum.get("fallback", min_tokens))
        min_tokens = max(min_tokens, fallback)
    elif minimum.get("mode") == "explicit":
        min_tokens = int(minimum["value"])
    else:
        raise ConfigError("unsupported min_chunk_tokens mode")
    maximum = rules.get("max_chunk_tokens", {})
    max_tokens = int(maximum["value"]) if maximum.get("mode") == "explicit" else int(training["sequence_length"])
    return ChunkConstraints(
        sequence_length=int(training["sequence_length"]), chunk_count=int(count["value"]),
        alignment=int(rules.get("alignment", 1)), min_chunk_tokens=min_tokens,
        max_chunk_tokens=max_tokens,
    )
