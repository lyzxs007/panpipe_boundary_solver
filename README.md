# ChunkPipe Boundary Solver

基于训练前静态配置构造 ChunkPipe 工作量模型，并求解满足长度与对齐约束的不均匀序列边界。实现与 LoongForge 训练执行路径解耦：不启动训练、不探测 GPU，也不依赖运行时吞吐数据。

## 设计目标

- 输入只包含训练前已知的模型、训练、并行配置和显式声明的经验先验。
- 将配置适配、系数构造、数学问题、求解算法、验证和序列化分层。
- 默认以理论 FLOPs 为目标单位；可选 `equivalent_flops` 使用预声明的相对效率先验。
- 目标是切分后 Chunk 计算均衡（逐设备 `max F + max B` 再取最大），输出可复算证书；不优化 PP stage 间的不均衡，也不等同于完整异质流水线 makespan。
- 求解器通过注册表替换，便于后续加入新的连续、整数或 flow-shop 算法。

## 数据流

```text
输入 YAML
  │
  ├─ config.py：语法与顶层契约
  ├─ adapters/：可注册的框架配置适配器（LoongForge 只是一个实现）
  ├─ providers/attention.py：按投影、核心、Indexer 三个正交维度组合能力
  ├─ coefficients.py：根据能力 provider 和模型配置生成解析系数
  └─ builder.py：组装 stage、约束和 WorkloadProblem
         │
         ├─ registry.py：选择或创建求解器
         ├─ solvers/*：生成候选边界和算法证书
         ├─ verification.py：从原始 stage 系数独立复算
         └─ serialization.py：写出边界及系数快照 YAML
```

`pipeline.py` 只负责编排上述步骤，不包含具体模型公式或求解逻辑。

## 工作量对象

每个流水 stage 由 `StageCost(fixed, linear, pair, routing, forward_fixed, forward_linear, forward_pair, forward_routing, length_square, forward_length_square)` 表示。`fixed/linear/pair/routing/length_square` 是前向+反向总量，`forward_*` 是其中的前向部分，反向部分是两者之差。区间 `[x,y]` 上每一类代价都是同一形式：

```text
C_p(x,y) = O_p + Phi_p(y) - Phi_p(x) + Q_p (y-x)^2 + Delta_p * sqrt(y-x)
Phi_p(z) = (A_p + B_p/2)z + B_p z^2/2
```

用总量系数得到 `T_p`，用前向系数得到 `F_p`，用差值得到 `B_p = T_p - F_p`。DSA 的 Indexer 打分项只有前向，因此 `F:B` 随 Chunk 位置变化。

`Q_p`（`length_square`）是 TP 组内 Indexer 瓶颈 rank 的附加项。fused DSA 路径在 TP 组内按序列连续切分 chunk 的 query 行，rank 越大前缀越长，chunk 的完成时间取最后一个 rank。按 TP 组总量计价，该 rank 的因果对数比 `pair` 计数多 `(1-1/TP)/2 · s^2`，因此 `Q_p = (1-1/TP)/2 · Indexer pair 系数`（decoder 层 Indexer 与 MTP block 的 Indexer 之和），只属于前向。`parallel.tensor_parallel` 为 1 或缺省时 `Q_p = 0`。Sparse Core Attention 每行代价被 top-k 封顶、权重 GEMM 按 head/hidden 切分，两者在 rank 间均衡，不产生该项。推导与代码依据见设计文档 §8.5。

问题目标是：

```text
minimize  max_g ( max_{i, p∈g} F_p(b_i, b_{i+1}) + max_{i, p∈g} B_p(b_i, b_{i+1}) )
```

`g` 是物理设备（同一 `pp_rank`）：VPP=1 时就是一个 stage，VPP>1 时是该设备上的所有虚拟阶段。1F1B 以 Chunk 为 micro-batch 调度，稳定阶段一个时间片在同一台设备上执行某个 Chunk 的前向和另一个序号 Chunk 的反向，所以设备 `g` 的时间片上界是 `F_g* + B_g*`（该设备自己的 F 峰值加 B 峰值）。不同设备的 F 峰和 B 峰不会落在同一个时间片里，因此先在设备内取 max 再对设备取 max；旧目标 `max_{i,p} F + max_{i,p} B` 把跨 stage 的两个峰值加在一起，只是更松的上界（两峰在同一 stage 时两者相等）。

零通信、VPP=1 时流水完成时间满足 `C_max ≤ (M·N + P − 1) · max_p (F_p* + B_p*)`（`M` 为序列数）：把每个 stage 的 F、B 补齐到 `F'_p + B'_p = c`，即可显式构造满足依赖的调度。每个 stage 内所有 F 相等、所有 B 相等且各 stage 的 `F+B` 相同时取等。若每个 stage 的每一项都有相同的前向占比 `r`，则 `F = rT`、`B = (1−r)T`，目标化为 `max T`。

这个界在 `M·N` 与 `P` 同量级时被 warmup/cooldown 主导，目标值更小不保证模拟 makespan 更短；本工具优化的是稳态时间片的均衡。

约束包含固定 chunk 数、总序列长度、最小/最大 chunk 长度和边界对齐。

## 目录职责

- `chunkpipe_solver/config.py`：加载 `chunkpipe-boundary-input/v1`，检查必需顶层字段。
- `chunkpipe_solver/adapters/`：把外部训练框架配置转换为建模所需的规范字段。目前提供 LoongForge YAML 适配器和直接声明参数的 inline 适配器，也支持通过 registry 注册其他框架。
- `chunkpipe_solver/providers/attention.py`：按注意力投影、注意力核心和 Indexer 能力组合公式；模型家族不绑定这些结构。
- `chunkpipe_solver/coefficients.py`：将 attention provider、Dense FFN、MoE 和路由波动项组合成可审计的 stage 系数；当前 FFN/MoE 公式仍集中在此处。
- `chunkpipe_solver/builder.py`：处理 PP/VPP 分层（layout 字符串或均匀切分）、可选 IndexShare 归属、模块放置和 chunk 约束。
- `chunkpipe_solver/layout.py`：解析 Megatron `pipeline-model-parallel-layout` 字符串为虚拟流水阶段。
- `chunkpipe_solver/domain.py`：框架无关的 stage、约束、问题和结果对象。
- `chunkpipe_solver/solvers/`：闭式、连续阈值、整数格点阈值和 DP 求解器。
- `chunkpipe_solver/registry.py`：求解器注册与 `auto` 选择策略。
- `chunkpipe_solver/verification.py`：不信任求解器缓存，逐边逐 stage 复算目标及约束。
- `chunkpipe_solver/serialization.py`：输出边界 YAML 和标准化系数快照。
- `tests/`：解析系数、算法等价性、异常约束和输出契约测试。

## 安装与运行

建议在本目录创建隔离环境后安装：

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
chunkpipe-boundary examples/glm5_2_pp8_n8.yaml
```

也可从源码直接运行：

```bash
PYTHONPATH=. python3 -m chunkpipe_solver examples/glm5_2_pp8_n8.yaml
```

运行后 CLI 打印所选求解器、目标值和边界；详细结果写入 `artifacts.output_path`，规范化系数写入可选的 `coefficient_snapshot_path`。

## 输入 YAML

顶层字段如下：

| 字段 | 作用 |
|---|---|
| `schema_version` | 当前必须为 `chunkpipe-boundary-input/v1` |
| `model` | 可选的模型身份；使用 `static_graph` 时还需要加载器、模型 YAML、预期身份和静态覆盖值 |
| `architecture` | 可选的注意力能力组合：`projection`、`core`、`indexer` |
| `training` | pretrain、序列长度、精度等训练前配置 |
| `parallel` | TP/PP/EP/ETP/CP/DP、VPP 及 PP/VPP decoder 边界或 layout 字符串 |
| `execution_semantics` | DSA 后端、Indexer 与 top-k padding 语义 |
| `workload_model` | 目标单位、系数来源、模块计入范围、路由先验 |
| `chunking` | 固定 chunk 数、边界对齐和长度约束 |
| `solver` | 算法、数值容差、迭代与 DP 预算 |
| `artifacts` | 输出边界与系数快照路径 |

相对路径均以输入 YAML 所在目录为基准。LoongForge 静态示例见 `examples/glm5_2_pp8_n8.yaml` 和 `examples/deepseek_v3_pp8_n8.yaml`。

### 流水线分层与 VPP（Virtual Pipeline Parallel）

`parallel.pipeline_partition` 支持三种方式描述虚拟流水阶段（共 `pipeline_parallel * virtual_pipeline_parallel` 个）：

1. **layout 字符串（推荐用于不均匀 / 交织切分）**：直接使用 Megatron `--pipeline-model-parallel-layout` 语法。

   ```yaml
   parallel:
     pipeline_parallel: 8
     virtual_pipeline_parallel: 2
     pipeline_partition:
       mode: layout
       layout: "Etttt|ttt|(tttt|)*5tttt|(tttt|)*7ttmL"
   ```

   每个 `|` 分隔一个虚拟阶段，单字符含义：`E`=embedding、`t`=decoder 层、`m`=MTP 层、`L`=输出 logits/loss；`(group)*N` 表示把 `group` 重复 `N` 次。阶段按 Megatron 调度顺序（vpp-rank 为外层、pp-rank 为内层）编号，即扁平序号 `i` 对应 `pp_rank = i % PP`、`vpp_rank = i // PP`。embedding、MTP 和输出 logits 的阶段归属由 layout 直接给出，无需再写 `module_placement`；所有 `t` 的数量之和必须等于 `num_decoder_layers`。

2. **默认 VPP 均匀切分**：`virtual_pipeline_parallel > 1` 但不给 layout 时，把 decoder 层均分为 `PP*VPP` 个连续组（`mode: uniform`，要求层数整除），或用 `mode: explicit` 显式给出长度为 `PP*VPP+1` 的 `decoder_layer_boundaries`。此时用 `module_placement`（使用虚拟阶段序号）声明 embedding/输出 logits/MTP 归属。

3. **单一 PP 分层（VPP=1）**：`decoder_layer_boundaries` 长度为 `PP+1`，`module_placement` 使用 PP stage 序号。

阶段命名：`VPP=1` 时为 `stage_{pp_rank}`；`VPP>1` 时为 `stage_p{pp_rank}_v{vpp_rank}`。目标按物理设备分组：同一 `pp_rank` 的虚拟阶段共用一台设备、共用时间片，组内 `max F` 与 `max B` 取遍所有 chunk 和该设备上的虚拟阶段，再对设备取最大。预声明系数没有 `pp_rank` 时每个 stage 自成一组。

### 静态解析系数

`coefficient_source: static_graph` 从模型结构和并行配置推导系数。`objective_unit: flops` 时所有效率比例固定为 1；`equivalent_flops` 才读取 `analytic_efficiency_priors`。这些比例必须在训练前声明，不能来自本次训练的 GPU 实测。

MoE 系统偏斜当前只支持 `uniform`。采样波动可禁用，或使用配置中给定置信度/相关因子的解析先验生成 `Delta_p`。

MoE 层分布来自模型配置本身，不做猜测：`moe_layer_freq` 支持逐层 0/1 列表、`[0]*k+[1]*n` 表达式（含 LoongForge 的 `${moe_freq:"..."}` 包装）以及整数频率。整数 `f` 按 Megatron/DeepSeek 语义解释为“层号满足 `i % f == 0` 且 `i >= first_k_dense_replace`”，不是“从 `first_k_dense_replace` 起全为 MoE”。无法解析、长度与 `num_layers` 不符，或声明了 `num_experts` 却既无 `moe_layer_freq` 也无 `first_k_dense_replace` 时直接报错。

### MTP 层的计入方式

只有当（虚拟）阶段实际放置了 MTP 层且 `accounting.include_mtp: true` 时才计入 MTP 代价；没有 MTP 的配置和阶段完全不受影响。计入时，MTP block 按“一个 decoder 层 + MTP 专有拼接投影（`12*hidden^2`）”记账，因此它同时贡献 `linear`、位置相关的 `pair` 和（MoE 时的）`routing`，而不是只加线性项。两个结构性假设写在 `_mtp_block_cost` 的 docstring 中：FFN 类型跟随最后一个 decoder 层；架构存在 Indexer 时 MTP block 自己拥有 Indexer，因为它在自己的偏移位置上做注意力，无法复用 decoder 栈通过 IndexShare 算出的索引。

### 激活重计算（Activation Recomputation）

`training.keep_activations_chunks: R` 声明 ChunkPipe 的激活重计算策略：最后 `R` 个 chunk 保留激活，前 `chunk_count - R` 个 chunk 在反向时重跑一次前向。缺省（不配置）或 `R == chunk_count` 表示不重算；`R = 0` 表示所有 chunk 都重算。

被重算的 chunk 前向代价不变，反向代价为 `B + F`（即前向+反向总量），重跑的前向计入反向时间片。`forward_*` 是相应 GEMM 的精确前向 FLOPs（如注意力 core 的 `2·M·N·K`、MLP 的 up/gate/down 三次 GEMM、Indexer 投影 `2·q_lora·H_idx·d_idx + 2·h·d_idx + 2·h·H_idx`），不是对总量的比例估计。预声明路径可直接在 `coefficient_overrides.stages[*]` 里写 `forward_*`；静态路径由 builder 从模型结构计算。

`grid_threshold` 与 `minimax_dp` 都把 chunk 序号传入代价函数，重算按序号计入反向。

### 预声明 stage 系数

`coefficient_source: predeclared`（也接受 `predeclared_override`）直接读取每个 stage 的 `fixed/linear/pair/routing`（以及可选的 `forward_fixed/forward_linear/forward_pair/forward_routing`，缺省为 0，即整段代价都算作反向）。TP 瓶颈 rank 项不会自动推导，需要时用可选的 `length_square/forward_length_square` 直接给出。该路径不要求模型加载器、模型 YAML 或 LoongForge 字段，适合复现实验、文档反推或接入其他解析模型；stage 数必须与 PP 一致。

### 模型与注意力结构

模型家族只描述身份或配置来源，不决定注意力公式。静态建模使用以下正交能力维度：

```yaml
architecture:
  attention:
    projection: mla       # mha / gqa / mla，或注册的新投影结构
    core: dense            # dense / sparse_topk，或注册的新核心结构
    indexer: none         # none / dsa_indexer，或注册的新 Indexer
```

因此同一个模型家族可以组合不同注意力结构；没有专用框架适配器时，仍可使用预声明 stage 系数。静态系数路径会将解析出的 capability 写入系数快照，便于审计。

扩展时在启动阶段调用 `register_attention_projection(name, provider)`、`register_attention_core(name, provider)` 或 `register_attention_indexer(name, provider)`。provider 接收标准化 `AttentionContext` 并返回 `AttentionTerms`；求解器、验证器和序列化层无需修改。框架适配器则通过 `register_model_adapter(name, factory)` 注册，两类 registry 的职责彼此独立。

## 扩展新结构

增加一种模型或 attention 结构时，先区分“配置解析”与“代价建模”两个问题。前者回答“如何读懂配置”，后者回答“读懂以后如何放入区间代价函数”。两者不应通过模型家族名称绑定在一起。

### 1. 解析模型配置

模型适配器只负责读取外部配置、应用训练前静态覆盖，并输出系数构造器使用的规范字段，例如 `hidden_size`、`num_attention_heads`、`q_lora_rank`、`qk_head_dim` 等。它不负责求解 Chunk 边界，也不应读取 GPU 吞吐。

- 如果新模型仍使用已有规范字段，只需要在 `architecture.attention` 中声明投影、核心和 Indexer，通常不需要新增模型家族代码。
- 如果新模型来自新的配置格式或训练框架，实现一个适配器的 `load_model`、`validate_partition` 和 `indexer_owner` 接口，然后注册：

```python
from chunkpipe_solver.adapters import register_model_adapter

register_model_adapter("my_framework", MyFrameworkAdapter)
```

- 适配器应将框架字段归一化为 provider 所需字段；例如不同框架的 `num_hidden_layers`、`n_layer` 最终统一为 `num_layers`。
- 如果没有适配器，或者只想复现实验，可以使用 `predeclared`，直接提供每个 PP stage 的系数；这条路径不需要模型文件。

### 2. 解析 attention 结构

attention 结构按三个独立能力注册，不按 `deepseek_mla`、`glm_dsa` 这类模型家族名称注册：

```python
from chunkpipe_solver.providers import (
    AttentionTerms,
    register_attention_core,
)


def my_core(ctx):
    # 只使用训练前已知的模型和执行语义参数。
    pair = 2.0 * ctx.heads * (ctx.qk_head_dim + ctx.value_dim)
    return AttentionTerms(
        core_pair=pair,
        metadata={"my_core_pair": pair},
    )


register_attention_core("my_core", my_core)
```

- `projection_linear`：投影和逐 token 计算，进入区间代价的线性系数 `A`。
- `sparse_linear`：按选中 token 数量计算、但不产生 prefix 交互的部分，也进入 `A`。
- `index_projection`、`index_backward`：Indexer 的线性工作量，分别按 GEMM/Indexer 先验折算后进入 `A`；`index_backward` 只有反向。
- `core_pair`：随历史 prefix 和当前区间交互增长的部分，进入二次/prefix 系数 `B`。
- `owner_pair`：只在拥有 Indexer 或其他 owner 能力的层计入的交互项，进入 `B`，由 stage 聚合器按层归属累加；只有前向。
- `*_forward`（`projection_linear_forward`、`index_projection_forward`、`sparse_linear_forward`、`core_pair_forward`）：对应项的前向部分，决定 F/B 拆分。

新增 projection、core 或 Indexer 时，只要它的工作量可以归入上述项，provider、系数组合器和现有求解器都不需要修改。组合结果会写入系数快照的 `attention_capabilities` 和数值 terms，便于检查实际选择了哪种结构。

### 3. 判断是否需要增加代价项

判断标准不是“结构名字是否新”，而是新结构对 Chunk 区间 `[x,y]` 的依赖形式是否仍能由当前 `StageCost` 表示。

可以归入现有项的情况：

| 新结构的工作量依赖 | 归入项 | 判定依据 |
|---|---|---|
| 每个 token 固定产生的计算 | `linear` | 对区间长度是 `O(y-x)` |
| 当前 token 与历史 prefix 交互 | `pair` | 可写成 `s*x + (s²+s)/2`，或等价势函数增量 |
| top-k、路由采样带来的平方根波动 | `routing` | 可写成 `Delta*sqrt(s)` |
| 每个 Chunk 的常数开销 | `fixed` | 与区间位置和长度无关的 `O_p` |

其中 `fixed` 是理论 `StageCost` 已有的表达能力，但当前静态 attention provider 的 `AttentionTerms` 尚未提供 fixed 字段，静态 builder 也要求 `per_chunk_fixed_cost.mode: zero` 并将 stage fixed 设为 0。新结构如果确实产生固定 Chunk 开销，需要先扩展 `AttentionTerms`、`LayerCoefficients` 和 builder 的聚合逻辑，不能仅靠注册 provider 宣称已经计入。

需要扩展代价模型的情况包括：

- 出现 `log(s)`、`s^alpha` 或其他不能表示为线性、pair、平方根项的长度依赖；
- 代价依赖多个历史 Chunk，而不是当前区间的 `(start, end)`；
- 新结构引入跨 Chunk 或跨 stage 的耦合；
- 计算边界由不规则 token 集合、内容特征或运行时状态决定；
- 固定项不再是每个 stage 的常数，而是随 Chunk 位置变化。

此时不能为了复用现有接口而强行塞进 `linear` 或 `pair`。应按以下顺序扩展：

1. 在 `StageCost` 或等价的代价接口中增加明确的参数或项；
2. 更新 `cost`、`max_end` 和必要的反解逻辑；
3. 更新 Grid/DP/连续求解器使用的可达性判断；
4. 更新 `verification.py`，确保验证器独立复算新项；
5. 更新序列化快照、配置契约和回归测试。

如果新项破坏了当前端点单调性，现有阈值搜索也不能直接复用，应改用能处理该结构的 DP 或新的状态空间求解器。若需要以完整 flow-shop makespan（含 warmup/cooldown 与 stage 间依赖）为目标，则需要扩展 `WorkloadProblem` 和求解器目标，不能只新增一个 attention provider。

### 4. 推荐扩展流程

```text
新配置格式？
  ├─ 否：复用已有 model adapter
  └─ 是：新增并注册 model adapter，归一化模型字段
              │
              ▼
新增 attention 能力？
  ├─ 是：注册 projection/core/indexer provider
  └─ 否：复用已有 capability 组合
              │
              ▼
检查区间依赖是否属于 linear/pair/routing/fixed
  ├─ 是：填充 AttentionTerms，复用现有 solver
  └─ 否：扩展 StageCost、求解器、验证和序列化
```

## 求解器

| 名称 | 适用范围 | 性质与主要复杂度 |
|---|---|---|
| `grid_threshold` | 规则 C2 对齐格点，任意 F/B 拆分，支持重算 | 先对每个设备组单独求精确最优，再对各组前向占比 `r_g` 的盒子做分支定界；每个盒子用可达判定二分求最小规模；单次可达判定 `O(PN log M)`；精确证书 |
| `minimax_dp` | 小规模规则格点或独立精确核验 | 每个状态保留逐组 `(max F_g, max B_g)` 向量的 Pareto 标签；受转移预算保护 |
| `auto` | 默认生产入口 | 始终使用 `grid_threshold`；`alignment=1` 仍表示整数 token 格点 |

其中 `P` 是 stage 数，`N` 是 chunk 数，`M=L/alignment`。DP 的 `max_grid_states` 实际作为转移预算，避免在 1M 上下文上意外触发二次爆炸。

`grid_threshold` 的精确性来自三点。

1. 单调性：给定逐组上限 `(a_g·C, β_g·C)`，"每个 chunk 在组 `g` 的所有 stage 上满足 `F ≤ a_g C` 且 `B ≤ β_g C`" 的可行性对 `C` 单调，两类代价都随终点递增、随起点递减，格点可达集仍是区间，可达性检查与单一阈值时相同。最小可行值 `H(a, β)` 二分到浮点相邻，最后一个不可行值（或均值下界）作为下界。
2. 比例分解：最优切分的值为 `C*` 时，每组都有实际前向占比 `r_g = F_g/(F_g+B_g)`，且它满足上限 `(r_g C*, (1−r_g) C*)`，所以 `C* = min_r H(r, 1−r)`。只有一组时这就是旧的一维 `θ = B/F` 搜索，区间下界 `g(θ2) + θ1·g(θ1)`。
3. 盒子下界：对 `l ≤ r ≤ u`，下界取三者最大：
   - 角点 `H(u, 1−l)`，此处各组上限都最松；
   - 按瓶颈组分情况：瓶颈组 `g` 满足 `F_g ≥ l_g·H(A_g)`、`B_g ≥ (1−u_g)·H(B'_g)`，其中 `A_g` 把 `g` 放在 `(l_g, 1−l_g)`、`B'_g` 放在 `(u_g, 1−u_g)`、其余组放在角点。瓶颈组未知，所以对 `g` 取最小；
   - 各组单独求出的精确最优的最大值。

   分支时优先切当前角点切分里 `F_g+B_g` 超出角点值最多的组，切点落在这个切分不可行的区间内，两个子盒子都排除它；否则切最宽的维度。

被系数逐项支配的设备组（其每个前向、反向（含重算反向）代价系数都不大于另一组的某个 stage）不会成为瓶颈，不参与搜索，也不进入 DP 标签；GLM-5.2 PP8 只剩 `stage_0` 和 `stage_4` 两组。停止条件、`lower_bound`、`gap`、`ratio_nodes`、`max_ratio_nodes`（默认 400，单组和联合搜索的节点合计）与原先相同，达到上限时 `exact_on_configured_domain` 为 false。

新增算法时继承 `solvers/base.py` 的 `BoundarySolver`，实现 `solve(problem, options)`，再通过 `register_solver(name, factory)` 注册。模型构造和输出层无需修改；新算法仍会经过统一独立验证。

## 输出与证书

边界输出包含：

- `boundaries` 与 `chunk_lengths`；
- 目标块（schema `chunkpipe-boundary-output/v2`）：`type: forward_backward_minimax`、单位、`value`、瓶颈设备组 `bottleneck_group` 及其 `forward_max`、`backward_max`（`value = forward_max + backward_max`），以及 `groups` 列表：每组的 stage、`forward_max`、`backward_max`、`slot = F+B` 和是否参与搜索 `searched`；
- 求解器名称及其适用域内的精确性声明；
- 算法附加信息（`grid_threshold` 为下界、gap、分支节点数、参与搜索的组、各组单独最优 `group_lower_bounds`、各组只限 F / 只限 B 时的最优值）；
- `pipeline` 块：`pipeline_parallel`、`virtual_pipeline_parallel`、layout 字符串，以及每个（虚拟）阶段的 `pp_rank`、`vpp_rank`、`decoder_range` 和模块归属；
- 每个 chunk 的 `forward` 与 `backward` 两块，各含逐（虚拟）stage 代价、瓶颈值、活跃 stage 和 `tight`（该 chunk 在瓶颈组上是否达到 `forward_max`/`backward_max`），以及是否重算、长度裁剪状态；开启 VPP 时每块还给出按物理设备（pp_rank）聚合的 `device_costs` 与 `device_bottleneck`；
- 总长度、对齐、长度限制与目标残差复算结果。

`exact_on_configured_domain` 仅说明对当前配置的逐设备 `max F + max B` 问题及该求解器声明的计算域成立，不代表真实训练 makespan 全局最优。系数快照用于审计最终进入求解器的数值，而非记录训练实测。

## 验证

```bash
PYTHONPATH=. python3 -m unittest discover -s tests -v
python3 -m compileall -q chunkpipe_solver tests
```

验证覆盖：静态 GLM-5.2 系数、Indexer 前向拆分、比例拆分下格点解恢复闭式切分 (2.5) 且等于 `max T` 的穷举最优、非比例 F/B 拆分（含重算）下格点求解/DP/穷举一致性及下界有效性、多设备组（含同设备多虚拟阶段）下格点求解/DP/穷举一致性、跨 stage 旧目标不小于新目标、零通信 1F1B 模拟的完成时间不超过 `(MN+P−1)` 倍目标、支配组剔除、前向不超过总量的校验、无效 IndexShare、不可行对齐约束、非有限数拒绝及输出单位。

## 当前边界

- 只支持 `training.phase: pretrain`。激活重计算以 `training.keep_activations_chunks` 建模（重跑的前向计入反向），仅 `grid_threshold`/`minimax_dp` 支持。
- 目标是逐设备 `max F + max B` 的最大值，只让切分后各设备的稳态时间片均衡；PP stage 之间的不均衡由层切分决定，本工具不处理，也不做完整 flow-shop completion-time 优化。`M·N` 与 `P` 同量级时 warmup/cooldown 占比大，目标更小不保证 makespan 更短。
- 不含显存约束；单个 chunk 过大时通过增大 `chunk_count` 解决。
- TP 按 fused DSA 路径（Indexer 按序列切分）建模；Megatron 原生 `dsa.py` 在每个 TP rank 重复计算 Indexer 的执行方式不在模型内。
- 内置静态模型适配器目前只有 LoongForge；注意力 provider 已按 MHA/GQA/MLA、Dense/Sparse Core 和 Indexer 能力解耦，其他框架可注册适配器或直接使用预声明系数。
- PP/VPP decoder 分层由输入显式给定（`decoder_layer_boundaries` 或 `pipeline-model-parallel-layout`）或均匀生成；本工具不优化流水层边界。
- 固定 chunk 数是 v1 契约；不规则合法边界集合或跨 chunk 历史约束需要新的状态空间求解器。
- 解析 FLOPs 与 `equivalent_flops` 都是训练前模型；最终真实性仍取决于公式和先验是否匹配目标执行语义。
