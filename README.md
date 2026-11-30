# ChunkPipe Boundary Solver

给定训练前的静态配置（模型结构 + 并行度 + chunk 数），求出 ChunkPipe 非均匀序列切分——即「序列切成哪几段、每段多长」，使各设备的 1F1B 稳态时间片尽量均衡。实现与训练执行解耦：不启动训练、不探测 GPU、不依赖运行时吞吐。

## 快速上手

建议在本目录建隔离环境：

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
chunkpipe-boundary examples/deepseek_v3_pp8_n8.yaml
```

也可直接从源码跑：

```bash
PYTHONPATH=. python3 -m chunkpipe_solver examples/deepseek_v3_pp8_n8.yaml
```

跑完 CLI 打印一行概要：

```text
solver=grid_threshold objective=<目标值> bottleneck=<瓶颈设备组> forward_max=<F峰> backward_max=<B峰>
boundaries=<逗号分隔的边界序列>
```

详细结果写入 `artifacts.output_path`，解析出的 stage 系数快照写入 `coefficient_snapshot_path`（若配置了）。`examples/` 下的样例：

- `deepseek_v3_pp8_n8.yaml` — MLA + Dense Core、无 Indexer、VPP=2、用 layout 字符串描述切分。
- `glm5_2_pp8_n8.yaml` — MLA + Sparse Top-k Core + Indexer、VPP=1、用显式 decoder 边界描述切分。
- `deepseek_v4_flash_tp8pp4_n8_1m.yaml` — Sparse CSA / HCA + SWA，按 `csa_compress_ratios` 分三类层。
- `qwen3_6_35b_a3b_tp2pp4_n8_256k.yaml` — Hybrid Linear + Dense（Gated DeltaNet + Gated Attention，3:1）。
- `kimi_k3_tp8pp8_n8_512k.yaml` — Hybrid Linear + Dense（KDA + Gated MLA，69 + 24 层，latent MoE）。
- `glm5_3_flash_tp8pp5_n8_1m.yaml` — Hybrid Linear + Sparse（KDA + KPool-DSA，34 + 11 层，mHC）。

## 输入样例与关键参数

输入是 `chunkpipe-boundary-input/v1` 契约的一份 YAML。下面以 `examples/deepseek_v3_pp8_n8.yaml` 为主线逐块说明，其余块用「关键参数」标注最常改动的点。

| 顶层字段 | 作用 |
|---|---|
| `schema_version` | 固定 `chunkpipe-boundary-input/v1` |
| `model` | 模型身份与静态覆盖值（用 `static_graph` 时需要加载器） |
| `architecture` | 注意力能力组合：`projection` / `core` / `indexer` |
| `training` | phase、序列长度、精度、激活重计算 |
| `parallel` | TP/PP/EP/…、VPP 及 decoder 边界或 layout |
| `execution_semantics` | DSA 后端与 top-k padding 语义 |
| `workload_model` | 目标单位、系数来源、模块计入范围、路由先验 |
| `chunking` | chunk 数、边界对齐、长度上下限 |
| `solver` | 算法与数值容差 |
| `artifacts` | 输出路径 |

所有相对路径以输入 YAML 所在目录为基准。

### `model` — 模型身份与静态覆盖

```yaml
model:
  loader: loongforge
  config_path: ../../chunkpipe_nonuniform/LoongForge/configs/models/deepseek3/deepseek_v3.yaml
  expected: { family: deepseek, num_decoder_layers: 61, hidden_size: 7168 }
  runtime_overrides:
    moe_router_topk: 8
    padded_vocab: { make_vocab_size_divisible_by: 128 }
    tensor_parallel_for_vocab: 8
```

- `loader`：模型配置适配器。目前只有 `loongforge`；`expected` 用于身份校验，防止读错模型。
- `runtime_overrides`：训练前已知、但可能不在模型 YAML 里的静态覆盖项（如 `moe_router_topk`）。
- **关键参数 `coefficient_source`**（在 `workload_model.accounting` 下）：`static_graph` 从模型结构自动算系数（需要上面的 loader/路径）；`predeclared` 则直接读每个 stage 的系数，**不需要模型文件**，适合复现实验或接入其它解析模型。

### `architecture` — 注意力结构（与模型家族解耦）

```yaml
architecture:
  attention:
    projection: mla       # mha / gqa / mla / shared_kv_mqa / gated_deltanet / kda
    core: dense           # dense / sparse_topk / csa / hca / swa / linear_recurrent
    indexer: none         # none / dsa_indexer / csa_indexer
```

三个维度独立声明，同一个模型家族可以组合不同注意力结构。DeepSeek-V3 是 `mla + dense + none`，GLM-5.2 是 `mla + sparse_topk + dsa_indexer`。

**混合层类型。** 不同层用不同注意力时，改用 `layer_types`（标签 → 一套注意力声明），不再写 `attention`：

```yaml
# 例：Qwen3.6-35B-A3B，Gated DeltaNet + Gated Attention（3:1，由 full_attention_interval 推导）
architecture:
  layer_types:
    linear: { projection: gated_deltanet, core: linear_recurrent, indexer: none }
    full:   { projection: gqa, core: dense, indexer: none, output_gate: true }
  # 可选：显式逐层标签（长度 = num_layers），优先于适配器推导
  # layer_pattern: [linear, linear, linear, full, ...]
  # 可选：MTP 块的层类型，默认取适配器推导，否则跟随最后一层
  # mtp_layer_type: full
```

```yaml
# 例：Kimi K3，KDA + Gated MLA（69 + 24 层，由 kimi_kda_layers 推导）
architecture:
  layer_types:
    linear: { projection: kda, core: linear_recurrent, indexer: none }   # 全秩输出门
    full:   { projection: mla, core: dense, indexer: none, output_gate: true }
```

```yaml
# 例：GLM-5.3-Flash，KDA + KPool-DSA（34 + 11 层，由 glm5_next 规则 i % 4 == 3 推导）
architecture:
  layer_types:
    linear: { projection: kda, core: linear_recurrent, indexer: none, gate_rank: 128 }  # 低秩输出门
    dsa:    { projection: mla, core: sparse_topk, indexer: dsa_indexer }  # K-pool 读 index_kpool: 4
  mtp_layer_type: dsa
```

```yaml
# 例：DeepSeek-V4-Flash，SWA / CSA / HCA（2 + 21 + 20 层，由 csa_compress_ratios 推导，MTP 块为 swa）
architecture:
  layer_types:
    swa: { projection: shared_kv_mqa, core: swa, indexer: none }
    csa: { projection: shared_kv_mqa, core: csa, indexer: csa_indexer, compress_ratio: 4 }
    hca: { projection: shared_kv_mqa, core: hca, indexer: none, compress_ratio: 128 }
```

完整输入见 `examples/qwen3_6_35b_a3b_tp2pp4_n8_256k.yaml`、`examples/kimi_k3_tp8pp8_n8_512k.yaml`、`examples/glm5_3_flash_tp8pp5_n8_1m.yaml`、`examples/deepseek_v4_flash_tp8pp4_n8_1m.yaml`。

- 逐层标签由适配器从模型配置推导：V4 的 `csa_compress_ratios`（0→`swa`、4→`csa`、其余→`hca`）、K3 的 `kimi_kda_layers`、Qwen 的 `full_attention_interval`、HF 风格的 `layer_types` 列表、`glm5_next` 的 `i % 4 == 3` 为 `dsa`。推导出多种层类型而输入只给了 `attention` 时直接报错。
- 每个标签可附带选项：`compress_ratio`（CSA/HCA 压缩率，须与 `csa_compress_ratios` 逐层一致）、`compress_overlap`、`output_gate`（输出门多一个 `H→heads·v` 投影）、`gate_rank`（KDA 低秩输出门）、`key_pool`（DSA Indexer K-pool，默认读 `index_kpool`）。其他键报错。
- 线性递归核的 chunk 大小读 `execution_semantics.linear_attention.chunk_size`（默认 64）。
- 求解器不变：每层按其类型取系数，再逐层累加到 stage 的 `linear` / `pair`。

### `parallel` — 并行度与流水切分（关键）

```yaml
parallel:
  tensor_parallel: 8
  pipeline_parallel: 8
  virtual_pipeline_parallel: 2
  expert_parallel: 8
  pipeline_partition:
    mode: layout
    layout: "Etttt|ttt|(tttt|)*5tttt|(tttt|)*7ttmL"
```

`pipeline_partition` 描述 `PP × VPP` 个虚拟阶段，有三种 `mode`：`layout`、`explicit`（缺省）、`uniform`。只要写了 `layout` 字符串，不管 `mode` 写的是什么都按 layout 走。

所有写法共用一套虚拟阶段编号：扁平序号 `i` 对应 `pp_rank = i % PP`、`vpp_rank = i // PP`（vpp-rank 在外层、pp-rank 在内层）。VPP=1 时 `i` 就是 stage 序号。

**写法 1：`mode: layout`（可表达不均匀切分和模块放置）**

```yaml
pipeline_partition:
  mode: layout
  layout: "Etttt|ttt|(tttt|)*5tttt|(tttt|)*7ttmL"
```

- Megatron `--pipeline-model-parallel-layout` 语法。`|` 分隔虚拟阶段，`E`=embedding、`t`=一层 decoder、`m`=MTP、`L`=输出 logits；`(group)*N` 把 group 重复 N 次。
- 阶段个数必须等于 `PP*VPP`，`t` 的总数必须等于 `num_decoder_layers`。
- embedding / logits / MTP 放在哪由字符串里的 `E`/`L`/`m` 决定，这时 `module_placement` 不生效。
- 也可以不写在 `pipeline_partition` 里，直接写 `parallel.pipeline_model_parallel_layout`，效果一样。

**写法 2：`mode: explicit`（显式给 decoder 层边界）**

```yaml
# 例：GLM-5.2，PP=8，VPP=1，78 层
pipeline_partition:
  mode: explicit
  decoder_layer_boundaries: [0, 10, 18, 26, 34, 46, 58, 70, 78]
  module_placement:
    embedding_stage: 0
    output_logits_stage: 7
    mtp_stage: 7
```

- `decoder_layer_boundaries` 长度必须是 `PP*VPP+1`，从 0 开始、到 `num_decoder_layers` 结束、严格递增。第 `i` 段 `[b_i, b_{i+1})` 就是第 `i` 个虚拟阶段的 decoder 层。
- VPP>1 时同样按扁平序号写。比如 PP=4、VPP=2、16 层，`[0, 2, 4, 6, 8, 10, 12, 14, 16]` 表示 pp_rank 0 拿 `[0,2)` 和 `[8,10)`，pp_rank 3 拿 `[6,8)` 和 `[14,16)`。只给 `PP+1` 个边界会直接报错。
- `module_placement` 填的是扁平虚拟阶段序号，取值范围 `[0, PP*VPP)`。不写时 `embedding_stage` 默认 0，`output_logits_stage` 和 `mtp_stage` 默认最后一个虚拟阶段 `PP*VPP-1`。整个块都可以省略。
- MTP 的全部层（`mtp_num_layers`，从模型配置读）整块放在 `mtp_stage` 上，不能拆到多个阶段。

**写法 3：`mode: uniform`（均匀切分）**

```yaml
pipeline_partition:
  mode: uniform
  module_placement: { embedding_stage: 0, output_logits_stage: 7, mtp_stage: 7 }
```

- 按 `num_decoder_layers / (PP*VPP)` 均匀切，层数必须能整除，否则报错。DeepSeek-V3 的 61 层不能整除，只能用 layout 或 explicit。
- `module_placement` 规则同 explicit。

**三种写法都会做的检查**

- 边界从 0 到 `num_decoder_layers`、严格递增（每个阶段至少一层）。
- 带 Indexer 的模型（`dsa_indexer_topk_freq > 1`，如 GLM-5.2）要满足 IndexShare 约束：每个阶段的起始层必须是拥有 Indexer 的层，否则报 `violates IndexShare`。上面 GLM-5.2 例子里的 10、18、26… 都是按这个约束挑的。
- 用 `coefficient_source: predeclared` 时不走上面的逻辑，`pipeline_partition` 可以省略；如果写了，必须是 `mode: explicit` 且边界长度为 `PP+1`，只作元数据。

目标按物理设备分组：同一 `pp_rank` 的虚拟阶段共用一台设备、共用时间片，`max F` 与 `max B` 在设备内取、再对设备取最大。

### `training` — 序列长度与激活重计算（关键）

```yaml
training:
  phase: pretrain
  sequence_length: 1048576
  keep_activations_chunks: 0
```

**`keep_activations_chunks: R`** 声明 ChunkPipe 激活重计算策略：最后 `R` 个 chunk 保留激活，前 `chunk_count - R` 个 chunk 反向时重跑一次前向。缺省或 `R == chunk_count` 表示不重算；`R = 0` 表示全部重算（本例）。重算 chunk 的反向代价为 `B + F`（重跑的前向计入反向时间片）。

### `workload_model` — 目标与代价来源（关键）

```yaml
workload_model:
  objective_unit: flops
  objective: forward_backward_minimax
  accounting:
    coefficient_source: static_graph
    per_chunk_fixed_cost: { mode: zero }
    include_output_logits: true
    include_mtp: true
  moe_routing:
    systematic_skew: { mode: uniform }
    sampling_fluctuation: { mode: disabled }
  analytic_efficiency_priors: { gemm: 1.0, indexer: 1.0, sparse_attention: 1.0 }
```

- `objective_unit`：`flops`（理论 FLOPs，效率比全为 1）或 `equivalent_flops`（读 `analytic_efficiency_priors` 折算）。
- `objective`：固定为 `forward_backward_minimax`，即逐设备 `max F + max B` 取最大。
- **`moe_routing`** 两个子项建模 MoE 路由不均衡（对应设计文档 §7.2 的两项）：
  - `systematic_skew`（系统性偏斜）：路由概率本身不均匀导致的确定性偏斜，正比于 `s_i`、守恒、不影响切分形状。目前只支持 `uniform`（= 完全均衡，不放大）。
  - `sampling_fluctuation`（采样波动）：概率均衡但样本量有限时，峰值 EP rank 随机多出的 `c_G√(k·s_i)` 个 token，是唯一进入 `Δ_p` 的 `√s` 项。`disabled` 不开；`gaussian_expected_max` / `analytical_multinomial_bound` 用解析先验生成 `Δ_p`（后者需配 `confidence`）。只有 `expert_parallel > 1` 时这项才可能非零。

### `chunking` — chunk 数与长度约束（关键）

```yaml
chunking:
  chunk_count: { mode: fixed, value: 16 }
  constraints:
    alignment: 128
    min_chunk_tokens: { mode: derive_grouped_gemm, tile_size: 128, fallback: 4096 }
    max_chunk_tokens: { mode: disabled }
```

- `chunk_count`：v1 只支持 `fixed`。
- `alignment`：所有边界按 128 tokens 对齐。
- **`min_chunk_tokens`**：`derive_grouped_gemm` 按 `ceil(num_experts × tile_size / moe_router_topk)` 推导（GroupedGEMM 的 M 维不能小于 tile，否则算力利用率下降），再与 `fallback` 取大；也可用 `mode: explicit` 直接给值。
- `max_chunk_tokens`：`disabled` 表示默认为完整序列长度。

### `solver` / `artifacts`

```yaml
solver: { algorithm: auto, integer: { relative_load_tolerance: 1e-13, absolute_load_tolerance: 1.0, max_iterations: 200, max_ratio_nodes: 400 }, fallback: { max_grid_states: 200000 } }
artifacts: { output_path: ../outputs/deepseek_v3_pp8_n8_boundaries.yaml, coefficient_snapshot_path: ../outputs/deepseek_v3_pp8_n8_coefficients.yaml, include_solver_certificate: true }
```

`algorithm: auto` 默认用 `grid_threshold`；`minimax_dp` 是小规模精确核对用。绝大多数情况保持默认即可。

## 代价模型与目标

每个流水 stage 由 `StageCost(fixed, linear, pair, routing, forward_fixed, forward_linear, forward_pair, forward_routing, length_square, forward_length_square)` 表示。`fixed/linear/pair/routing/length_square` 是前向+反向总量，`forward_*` 是其中的前向部分，反向是两者之差。区间 `[x,y]` 上代价形式统一为：

```text
C_p(x,y) = O_p + Phi_p(y) - Phi_p(x) + Q_p (y-x)^2 + Delta_p * sqrt(y-x)
Phi_p(z) = (A_p + B_p/2) z + B_p z^2/2
```

其中 `linear`→`A`（每 token）、`pair`→`B`（每因果 (q,k) 对）、`routing`→`Δ`（每 `√s`）、`length_square`→`Q`（TP 组内 Indexer 瓶颈 rank 的 `s²` 项，`Q_p = (1-1/TP)/2 × Indexer pair 系数`，仅前向）。用总量系数得 `T_p`、前向系数得 `F_p`、差值得 `B_p`。

问题是：

```text
minimize  max_g ( max_{i, p∈g} F_p(b_i, b_{i+1}) + max_{i, p∈g} B_p(b_i, b_{i+1}) )
```

`g` 是物理设备（同一 `pp_rank`）。1F1B 稳态一个时间片在同一设备上跑某个 chunk 的前向和另一个 chunk 的反向，所以设备 `g` 的时间片上界是 `F_g* + B_g*`（该设备自己的 F 峰 + B 峰）；不同设备的峰不落在同一时间片，故先在设备内取 max 再对设备取 max。

系数推导、forward/backward 拆分、`Q_p` 的来源与各 attention/MoE 项的公式见设计文档 `chunkpipe_dsa_moe_workload_model.md`（§5、§7、§8）。

## 目录职责

- `chunkpipe_solver/config.py` — 加载 `chunkpipe-boundary-input/v1`，检查必需顶层字段。
- `chunkpipe_solver/adapters/` — 框架配置 → 规范字段。现有 LoongForge 与 inline 适配器，可注册新框架；`layer_types.py` 从模型配置推导逐层注意力类型。
- `chunkpipe_solver/providers/attention.py` — 按投影/核心/Indexer 三维度组合公式。
- `chunkpipe_solver/coefficients.py` — attention provider + FFN + MoE（含 latent MoE）+ mHC + 路由项 → 每种层类型一套系数。
- `chunkpipe_solver/builder.py` — PP/VPP 分层、IndexShare 归属、模块放置、chunk 约束 → `WorkloadProblem`。
- `chunkpipe_solver/layout.py` — 解析 Megatron layout 字符串为虚拟阶段。
- `chunkpipe_solver/domain.py` — 框架无关的 stage、约束、问题与结果对象。
- `chunkpipe_solver/solvers/` — 闭式、连续阈值、整数格点阈值与 DP 求解器。
- `chunkpipe_solver/registry.py` — 求解器注册与 `auto` 选择。
- `chunkpipe_solver/verification.py` — 不信求解器缓存，逐边逐 stage 复算目标与约束。
- `chunkpipe_solver/serialization.py` — 输出边界 YAML 与系数快照。
- `tests/` — 系数、算法等价性、异常约束与输出契约测试。

## 输出与证书

边界输出包含：

- `boundaries` 与 `chunk_lengths`；
- 目标块（`chunkpipe-boundary-output/v2`）：`value`、瓶颈设备组 `bottleneck_group` 及 `forward_max`/`backward_max`（`value = forward_max + backward_max`）、每组的 `slot = F+B` 与是否参与搜索；
- 求解器名称及配置域内精确性声明（`exact_on_configured_domain`）；
- `grid_threshold` 的算法附加信息：下界、gap、分支节点数、各组单独最优下界；
- `pipeline` 块：PP/VPP/layout 与每个（虚拟）阶段的 `pp_rank`/`vpp_rank`/`decoder_range`/模块归属；
- 每个 chunk 的 `forward`/`backward` 两块，各含逐 stage 代价、瓶颈值、`tight`、是否重算；VPP 开启时另给按设备聚合的 `device_costs`；
- 总长度、对齐、长度限制与目标残差复算。

`exact_on_configured_domain` 仅对当前配置的逐设备 `max F + max B` 问题及求解器声明的域成立，不代表真实训练 makespan 全局最优。系数快照用于审计最终进入求解器的数值。

## 求解器

| 名称 | 适用范围 | 性质与主要复杂度 |
|---|---|---|
| `grid_threshold` | 规则 C2 对齐格点，任意 F/B 拆分，支持重算 | 先对每个设备组单独求精确最优，再对各组前向占比 `r_g` 的盒子做分支定界；每个盒子用可达判定二分求最小规模；精确证书 |
| `minimax_dp` | 小规模规则格点或独立精确核验 | 每状态保留逐组 `(max F_g, max B_g)` Pareto 标签，受转移预算保护 |
| `auto` | 默认入口 | 始终用 `grid_threshold` |

`grid_threshold` 的精确性来自三点：给定逐组上限时可达性对 `C` 单调（两类代价随终点递增、随起点递减）；最优值满足 `C* = min_r H(r, 1-r)`（`r_g` 是各组实际前向占比）；盒子下界取角点、按瓶颈组分、各组单独最优三者最大。被系数逐项支配的设备组不参与搜索。

新增算法时继承 `solvers/base.py` 的 `BoundarySolver`，实现 `solve(problem, options)`，再 `register_solver(name, factory)` 注册；模型构造与输出层无需改，新算法仍走统一独立验证。

## 扩展新结构

先区分两个正交问题：**配置解析**（怎么读懂配置）与**代价建模**（读懂后怎么放进区间代价函数），两者不要用模型家族名绑在一起。

### 1. 解析模型配置

模型适配器只负责读外部配置、应用静态覆盖，输出 provider 用的规范字段（`hidden_size`、`q_lora_rank` 等），不做求解。

- 新模型仍用现有字段：只需在 `architecture.attention` 声明投影/核心/Indexer，通常无需新代码。
- 新配置格式/框架：实现适配器的 `load_model`、`validate_partition`、`indexer_owner`，再 `register_model_adapter("my_framework", MyFrameworkAdapter)`。混合模型可再实现可选的 `layer_types(model)` / `mtp_layer_type(model)`；不实现时在输入里写 `architecture.layer_pattern`。
- 没有适配器或只想复现实验：用 `predeclared` 直接给每 stage 系数。

### 2. 解析 attention 结构

按三个独立能力注册，不按模型家族名：

```python
from chunkpipe_solver.providers import AttentionTerms, register_attention_core

def my_core(ctx):
    pair = 2.0 * ctx.heads * (ctx.qk_head_dim + ctx.value_dim)
    return AttentionTerms(core_pair=pair, metadata={"my_core_pair": pair})

register_attention_core("my_core", my_core)
```

各项含义：`projection_linear`/`sparse_linear` 进 `linear`（每 token）；`index_projection`/`index_backward` 进 `linear`（后者仅反向）；`core_pair` 进 `pair`（随历史 prefix 增长）；`owner_pair` 进 `pair`（仅拥有 Indexer 的层，仅前向）；`*_forward` 系列决定 F/B 拆分。新增能力只要能归入这些项，provider、系数组合器与求解器都不用改。

### 3. 判断是否需要增加代价项

判断标准不是「结构名字新不新」，而是它对区间 `[x,y]` 的依赖能否由现有 `StageCost` 表达：

| 依赖形式 | 归入项 |
|---|---|
| 每 token 固定计算 | `linear` |
| 当前 token 与历史 prefix 交互 | `pair` |
| top-k / 路由采样的平方根波动 | `routing` |
| 每 chunk 常数开销 | `fixed`（注意：`AttentionTerms` 尚无 `fixed` 字段，静态 builder 要求 `per_chunk_fixed_cost.mode: zero`，需要时先扩展聚合逻辑） |

出现 `log(s)`、`s^alpha`、依赖多个历史 chunk、跨 chunk/stage 耦合、或固定项随位置变化等，不能硬塞进现有项，应按顺序扩展：`StageCost` 加项 → 更新 `cost`/`max_end` → 更新求解器可达性 → 更新 `verification.py` → 更新序列化与测试。破坏端点单调性时需换 DP 或新状态空间求解器；要做完整 flow-shop makespan 需扩展 `WorkloadProblem` 与求解器目标，而非只加 provider。

## 验证

```bash
PYTHONPATH=. python3 -m unittest discover -s tests -v
python3 -m compileall -q chunkpipe_solver tests
```

覆盖：静态 GLM-5.2 系数、Indexer 前向拆分、格点解恢复闭式切分、非比例 F/B（含重算）下各求解器与穷举一致性、多设备组一致性、跨 stage 旧目标不小于新目标、零通信 1F1B 完成时间上界、支配组剔除、前向不超总量、无效 IndexShare、不可行对齐与非有限数拒绝。

## 当前边界

- 只支持 `pretrain`；激活重计算仅 `grid_threshold`/`minimax_dp` 支持。
- 目标是逐设备 `max F + max B` 取最大，只均衡稳态时间片；不处理 PP 层间不均衡，不做完整 makespan。`M·N` 与 `P` 同量级时 warmup/cooldown 占比大，目标更小不保证 makespan 更短。
- 不含显存约束；TP 按 fused DSA 路径建模，Megatron 原生每个 TP rank 重复算 Indexer 的方式不在模型内。
- 内置模型适配器目前只有 LoongForge；其他框架可注册适配器或直接用 `predeclared`。
- PP/VPP decoder 分层由输入给定或均匀生成，本工具不优化层边界。
- 固定 chunk 数是 v1 契约；不规则边界集合或跨 chunk 历史约束需新状态空间求解器。
- 解析 FLOPs 与 `equivalent_flops` 都是训练前模型，最终真实性取决于公式与先验是否匹配目标执行语义。
- 新增注意力原语的近似：SWA 按每 token 满窗口计；HCA/CSA 压缩条目按 `t/m` 连续可见；线性递归核按 chunked delta-rule 的 `2·nv·(3·dk·dv + C·(3·dk + 2·dv))` 计，不含 C³ 三角求解与每 chunk 的 state 传递（后者是常数，不改变最优边界）。
