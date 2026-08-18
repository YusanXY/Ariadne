# Huge 扩大融合边界的收益消融与理论代价模型

![MegaMoE 与 Huge 扩大边界时序对照](D:/work/agent4kernel/reports/megamoe-vs-huge-boundary-timeline.png)

更新时间：2026-08-14  
目标：回答 Huge 的收益究竟来自哪里，以及为什么“扩大边界后的 Huge”可能比“MegaMoE 加若干外围算子”更快。

## 1. 首先澄清比较对象

“MegaMoE + 边界”有两种完全不同的含义。

### 情形 A：MegaMoE 是黑盒，外围算子串接

```text
gate/top-k/quant
       |
       v
[ opaque MegaMoE ]
       |
       v
materialize y
       |
TP collective -> shared add -> mHC post
```

这种组合仍有完整输出、算子边界、bulk completion 和 framework 调度。Huge 有明确机会更快。

### 情形 B：MegaMoE core 接入 Huge 的扩大边界

```text
producer epilogue
       |
       v
[ MegaMoE routed core ] -- tile/contribution ready --> [ TP/shared/mHC consumer tail ]
       ^                                                       |
       +----------- GPU slot / epoch / ownership --------------+
```

如果 MegaMoE 暴露可流式消费的 slot、允许自定义 epilogue，并接入与 Huge 相同的 GPU 控制链，那么它已经不再是普通的“MegaMoE + 外围边界”，而是“MegaMoE core + Huge graph runtime”。此时 Huge 没有仅由名字带来的必然优势；该组合反而很可能成为最佳方案。

因此正确的理论命题是：

> 收益来自扩大控制和数据优化域后获得的新图变换，而不是来自“边界大”本身。如果 MegaMoE 也实现完全相同的跨边界图变换，双方会收敛到同一类实现。

## 2. 扩大边界可以产生的五类真实收益

### 2.1 删除中间数据物化

黑盒边界通常要求生产者写出完整 tensor，消费者再重新读取或转换：

```text
producer registers
    -> global intermediate
    -> layout/copy/quant kernel
    -> consumer registers
```

扩大边界后可以改写成：

```text
producer epilogue
    -> consumer-layout symmetric slot
    -> consumer load
```

删除的代价包括：

- 中间 tensor 的一次 global store；
- 一次或多次 global load；
- layout/quant/copy kernel；
- allocator/metadata 和 launch；
- L2/HBM 污染。

理论节省可粗略写成：

```text
S_materialize = bytes_removed / effective_memory_bandwidth
                + removed_layout_kernel_time
                + removed_launch_gap
```

Huge 的 GEMM2 直写 symmetric slot、packed TopK 消费和 deferred-raw 属于这一类。

### 2.2 把 bulk synchronization 缩小为局部 ready

黑盒算子的返回语义通常是“整个输出完成”。即使部分专家、tile 或 token 已经就绪，下游也不能开始：

```text
rank 0 done ----+
rank 1 done ----+--> all-rank barrier --> consumer starts
rank 2 done ----+
rank 3 slow ----+
```

扩大边界后可把完成条件细化为：

```text
slot(expert, tile, epoch).ready --> corresponding consumer tile starts
```

收益不是 barrier 指令本身的几微秒，而是被 barrier 暴露出来的 rank-tail：

```text
S_sync = old_exposed_wait - new_exposed_wait
```

只有位于关键路径上的等待被缩短才产生端到端收益。把 Host event 改成 CUDA event、但保持相同 producer/consumer 顺序，不会产生这一项收益。

### 2.3 扩大可见的独立工作集合

MegaMoE 的内部 scheduler 只能看见其 kernel 内部任务。它看不见 SGLang 边界外的 shared expert、TP tail、mHC post 或下一模块准备工作。

扩大边界后，调度器可以看到新的独立分支：

```text
                 +--> routed expert -------------------+
input/local rows |                                      |
                 +--> shared expert ----+               |
                                       |               |
communication wait --------------------+--> GPU join --> mHC post
```

原串行时间近似为：

```text
T_serial = T_routed + T_shared + T_tail
```

若 shared 能被 routed/通信完全覆盖：

```text
T_overlap = max(T_routed, T_shared) + T_tail
```

可获得的理论上限为：

```text
S_overlap <= min(T_routed, T_shared)
```

实际收益还要扣除 stream/event、资源竞争、cache 干扰和 rank imbalance。

Huge 当前让 shared expert 在 alternate stream 上执行，并在 GPU tail 与 routed 分支汇合，属于这一类。当前被测 SGLang Eager MegaMoE 没有启用内部 shared-expert 融合，因此这是现有部署的真实差异；如果 MegaMoE 启用相同 shared overlap，该项不再是 Huge 独占收益。

### 2.4 合成连续的通信和归约

MoE、TP 和 residual/mHC 之间常出现连续的数据变换：

```text
EP combine -> materialize MoE y -> TP reduce -> shared add -> mHC post
```

若数值语义允许，可以重新因式分解为：

```text
GEMM2 contribution
    -> destination TP/EP accumulator
    -> one consumer reduction
    -> shared add + mHC post
```

这会减少：

- 一个 EP combine tensor；
- 一个 TP partial tensor；
- 多次完整 hidden-vector traversal；
- 两个 collective 之间的串行边界；
- 每一级独立的完成通知。

该收益取决于结合律、路由权重应用位置、BF16/FP32 累加顺序以及 TP/EP rank 拓扑。为了保持精度，可能仍需固定 top-k 顺序或保留局部 FP32 accumulator。

Huge 的“GEMM2 partial 直写 -> NVLS -> shared add -> mHC post”属于这一类，也是相对黑盒 MegaMoE 边界最有价值的改写之一。

### 2.5 将控制所有权留在 GPU

传统框架边界通常意味着 Host 再次参与：

- 选择下一 kernel；
- 整理 tensor/shape/offset；
- record/wait event；
- 发起 collective；
- 决定 buffer 是否可复用。

Huge 通过预绑定 descriptor、双缓冲 slot、ready/done epoch 将这些状态跨 kernel 保留在 GPU：

```text
producer release ready(epoch)
consumer acquire ready(epoch)
consumer release done(epoch)
next producer acquire done(epoch)
```

它的主要价值不是少执行几行 Python，而是允许下一阶段在 GPU 条件满足时立即前进，并避免为了 Host 可见性而建立更强的同步。

历史 v77a 表明：仅把 PyTorch Event 包装替换成原生 CUDA event，而不改变 GPU DAG，几乎没有性能收益。因此“Host 削减”必须与更早的 GPU 可见进度、buffer ownership 或 launch batching 同时发生，才是有效优化。

## 3. 净收益模型

扩大边界或融合后的净收益应写成：

```text
Delta_T = S_materialize
          + S_sync
          + S_overlap
          + S_comm_compose
          + S_host_gap
          + S_locality
          - P_lower_parallelism
          - P_resource_contention
          - P_control_metadata
          - P_load_imbalance
          - P_numerical_constraints
```

其中：

- `S_materialize`：删除中间 tensor/layout/copy；
- `S_sync`：缩小 bulk barrier 后减少的暴露等待；
- `S_overlap`：新进入窗口的独立计算；
- `S_comm_compose`：连续 EP/TP/尾部归约合成；
- `S_host_gap`：真正从关键路径删除的 Host/launch gap；
- `S_locality`：producer layout、cache 和 local-row 复用；
- `P_lower_parallelism`：融合后 CTA 数、tile 分工或 occupancy 下降；
- `P_resource_contention`：shared/routed 并行造成的 SM、L2、HBM、NVLink 争用；
- `P_control_metadata`：slot counter、atomics、polling；
- `P_load_imbalance`：专家/rank 尾部；
- `P_numerical_constraints`：为维持累加顺序增加的同步或中间状态。

只有 `Delta_T > 0` 的融合才是有效融合。kernel 数下降并不直接出现在这个判据里，因为它只是可能影响 `S_host_gap` 或 `S_materialize` 的间接变量。

## 4. 当前已有证据能归因到什么程度

### 4.1 粗粒度历史增量

| 版本变化 | Req16 TTFT 变化 | Req128 TTFT 变化 | 可以支持的解释 |
|---|---:|---:|---|
| Huge DP4 初始 -> v71 | 642.5 -> 473.8 ms，减少 168.7 ms | 4298.0 -> 3783.4 ms，减少 514.6 ms | NVLS、HADD2、GPU epoch 等组合收益很大，但多个改动捆绑，不能进一步拆分 |
| v71 -> v72 | 减少 8.7 ms | 减少 50.3 ms | routed scale 折入 finalize，减少独立边界/遍历 |
| v72 -> v74 | 减少 3.6 ms | 减少 14.4 ms | packed TopK 直接消费，减少中间布局 |
| v75 -> v76 | 减少 10.4 ms | 减少 18.8 ms | deferred-raw 删除 generic helper/copy/metadata 边界 |
| v76 -> v77a | 慢 0.8 ms | 慢 17.8 ms | 只改 Host event 形式、GPU DAG 不变，没有稳定收益 |
| v76 -> v77b | 慢 5.7 ms | 慢 45.8 ms | 物理融合减少 kernel，但内部并行度和工作分配恶化 |

这些历史版本说明边界优化确实有效，但不能把 v71 的巨大提升单独归给 NVLS、epoch 或 shared overlap。需要重新构造严格消融。

### 4.2 v77b 是“融合不等于更快”的直接证据

Req128：

- kernel 数从 40,984 降到 40,712，减少 272 个；
- capture span 从 3754.482 ms 增到 3815.314 ms，增加 60.832 ms；
- 融合 kernel 累计 2754.567 ms；
- 原 v76 的 TopK finalize + NVLS 累计 2529.196 ms；
- 融合体内部多耗时 225.371 ms，即增加 8.91%。

主要原因是融合 kernel 用 592 个 persistent CTA 承担原本高并行 TopK 和 NVLS 两种不同形状的工作，每个 CTA 在 TopK phase 串行处理约 221 个 token。边界扩大带来的 launch/中间状态节省，被 `P_lower_parallelism` 覆盖。

### 4.3 v77d/v77e 是 progress/resource contract 的证据

- v77d 的 cooperative grid 占满可驻留 CTA；consumer 等待 shared-ready，但 shared producer 无法获得驻留资源，形成 GPU 资源死锁。
- v77e 为 shared producer 保留驻留槽后恢复正确运行，但融合 kernel 并行度下降，Req128 capture span 比 v76 增加约 2.80%。

这说明扩大边界允许 GPU 端等待，但等待协议必须同时证明：

```text
dependency correctness + memory visibility + producer forward progress
```

否则逻辑上合法的融合会在物理调度上失败。

## 5. 必须执行的两层消融设计

### 5.1 第一层：Core 与 Boundary 的 2 x 2 正交实验

这是回答“为什么比 MegaMoE + 边界更快”的关键实验。

| Routed core | SGLang/MegaMoE 原边界 | Huge 扩大边界 |
|---|---|---|
| MegaMoE core | `T_MS` | `T_MH` |
| Huge/FlashInfer core | `T_HS` | `T_HH` |

需要严格对齐量化、权重、top-k、capacity、输入和输出语义。

计算：

```text
Mega core 上的边界收益 = T_MS - T_MH
Huge core 上的边界收益 = T_HS - T_HH
core 收益（原边界）     = T_MS - T_HS
core 收益（Huge 边界）  = T_MH - T_HH

边界与 core 的交互项 = (T_MS - T_MH) - (T_HS - T_HH)
```

解释方式：

- 若 `T_MH` 已接近或优于 `T_HH`，说明主要创新是 Huge boundary/runtime，而不是 Huge routed core；应复用 MegaMoE core。
- 若 `T_HH` 显著优于 `T_MH`，再用 B->C routed-core profile 判断是计算内核更快，还是 Huge core 暴露了 MegaMoE API 无法提供的流式边界。
- 若两种 core 使用 Huge boundary 都获得类似收益，说明边界优化具有通用性，论文论点反而更强。
- 若 `T_MH` 没有收益，需判断是 MegaMoE 已内部隐藏相同成本，还是黑盒 API 阻止跨边界改写。

### 5.2 第二层：Huge Boundary 内部逐项消融

以同一个 routed core 固定不变，构造以下版本：

| ID | 开启的特性 | 要隔离的收益 |
|---|---|---|
| B0 | 原始完整输出和 framework 边界 | 基线 |
| B1 | producer/GEMM2 直写 consumer-layout slot | 中间物化与 layout |
| B2 | B1 + NVLS direct reduction | TP collective 合成 |
| B3 | B2 + shared/routed overlap | 新增独立工作重叠 |
| B4 | B3 + GPU ready/done + double buffer | Host/stream ownership 与提前前进 |
| B5 | B4 + shared add/mHC consumer tail | 尾部遍历与归约合成 |
| B6 | B5 + packed TopK/deferred-raw/helper removal | 小边界和元数据清理 |
| B7 | B6 + tile/expert-ready streaming | bulk barrier 与 rank-tail 缩小 |

每个版本都必须保持同样的 kernel 内部实现，除该项必需的接口变化外不得同时改 tile/CTA/算法。

### 5.3 为什么还需要反向消融和交互实验

这些收益不是可简单相加的。例如：

- 直写 slot 只有与 NVLS consumer 组合时才可能删除 intermediate；
- shared overlap 依赖 GPU join/ready；
- mHC fusion 可能依赖 NVLS 输出布局；
- tile-ready 可能改变 MegaMoE 的内部调度。

因此除 B0->B7 的前向构建外，还要从最佳 B7 做 leave-one-out：每次关闭一个特性。对强交互对至少做四格实验：

- direct-write x NVLS；
- shared-overlap x GPU-ready；
- NVLS x mHC-tail；
- producer-quant x tile-ready。

若测试预算允许，可以从随机特性排列中采样 16 到 32 条路径，计算近似 Shapley contribution，避免把顺序效应错误归给最后加入的特性。

## 6. 每个消融必须测什么

### 6.1 统一 GPU 时间边界

```text
A: gate input ready
B: top-k/quantized routed input ready
C: routed contribution ready
D: EP combine/MoE y ready
E: TP/shared/mHC 后 layer output consumable
```

报告：

- `A->B`：gate/top-k/pre-dispatch；
- `B->C`：routed compute；
- `C->D`：EP contribution/combine；
- `D->E`：外围 TP/shared/mHC；
- `A->E`：整个扩大边界关键路径。

当 direct-reduce 消除了 D 这个物理点时，保留一个逻辑 timestamp，记录“如果需要完整 MoE y，最晚何时已语义就绪”。

### 6.2 关键路径指标

| 收益类别 | 必测指标 |
|---|---|
| 删除物化 | intermediate bytes、global read/write bytes、layout/copy kernel、L2/HBM traffic |
| 缩小同步 | barrier wait、slot-empty wait、各 rank ready timestamp、rank-tail |
| 增加重叠 | shared/routed/communication envelope、真正 overlap 时间、资源竞争后的 slowdown |
| 通信合成 | EP/TP payload bytes、collective 数、NVLink/NVLS 有效带宽、重复遍历次数 |
| GPU 控制 | CUDA API gap、event/launch 数、ready->consumer-start latency、polling 指令/SM 占用 |
| 内部损失 | SOL、MFU、Tensor Core active、occupancy、registers、CTA、stall reason |

“重叠率”不能只按 kernel duration 求面积，还要报告重叠是否缩短 `A->E`。两个 kernel 即使时间线上重叠，如果互相争抢资源导致主分支等量变慢，净收益仍为零。

## 7. 对 MegaMoE 的理论比较

### 7.1 Huge 为什么可能比黑盒 MegaMoE + 外围算子快

黑盒 MegaMoE 的成本近似为：

```text
T_blackbox = T_pre
             + T_mega
             + T_bulk_complete
             + T_materialize_y
             + T_tp
             + T_shared_visible
             + T_mhc
             + T_framework_gaps
```

扩大边界后的链路近似为：

```text
T_graph = startup
          + critical_path(
                routed_tiles,
                shared_tiles,
                communication_tiles,
                TP/NVLS consumer,
                mHC tail)
          + drain
          + control_overhead
```

`T_graph` 能更低的原因是：

1. `T_materialize_y` 可以消失；
2. `T_bulk_complete` 可被多个局部 ready 替代；
3. `T_shared_visible` 可进入 routed/communication 窗口；
4. EP combine、TP reduce、shared add、mHC 可减少遍历或合成；
5. framework gap 不再把可并行阶段人为串行化；
6. producer 直接生成 consumer layout，减少无效字节和 cache 污染。

### 7.2 Huge 为什么不一定比“完全接入后的 MegaMoE”快

若 MegaMoE：

- pre-dispatch 已融合到 producer；
- shared expert 已在其 scheduler 内重叠；
- 输出 epilogue 可直写 TP/NVLS consumer slot；
- 暴露 tile/contribution-ready；
- mHC tail 接入同一 GPU ownership protocol；

那么上述大多数收益也适用于 MegaMoE。此时胜负转化为：

- MegaMoE persistent scheduler 的 L1/L2/通信效率；
- Huge 多 kernel chain 的异构 kernel 复用和资源弹性；
- 两者在目标 workload 下的 rank skew、occupancy 和 progress 成本。

这也是为什么推荐先实现 `MegaMoE core + Huge boundary`。若它比当前 Huge 更快，说明我们的核心贡献是控制链和边界编译，而不是必须拥有一套自研 routed GEMM。

## 8. 基于现有数据的暂定收益排序

在严格消融完成前，只能给出有置信区间的排序，不能给出最终百分比分摊。

| 预计重要性 | 收益来源 | 当前证据 |
|---:|---|---|
| 1 | TP partial 直写 + NVLS + shared/mHC 尾部合成 | v71 组合提升最大；v76 Nsys 中该尾部是关键大块，但需拆分 |
| 2 | shared/routed 并行与 local-row 数据本地化 | 当前 Eager MegaMoE 未内部融合 shared；Req16 优势更大，符合固定边界成本/重叠收益特征 |
| 3 | 删除 generic output、copy、layout 和 metadata 边界 | v72/v74/v76 都有小而稳定的增量 |
| 4 | attention/整层 executor 的跨模块本地化 | 属于 Huge E2E 优势，但不是 MoE boundary 单独贡献，必须单列 |
| 5 | 单纯 Host event 包装削减 | v77a 无收益，当前优先级低 |
| 6 | 不考虑资源模型的单 physical kernel 融合 | v77b-v77e 为负收益，应由 autotune/progress verifier 约束 |

Req16 相对 MegaMoE 的时延下降为 138.9 ms，Req128 为 296.9 ms；但相对比例从 23.18% 降到 7.45%。这说明当前优势很可能包含大量固定边界、并行重叠和外围路径收益，而 MegaMoE 主计算在高负载下摊销更好。若希望 Req128 继续扩大优势，必须减少主计算期间真正暴露的通信/rank-tail，或让更多外围工作进入该窗口，而不是继续只删小 launch。

## 9. 最小可执行实验顺序

1. 为 A/B/C/D/E 加 GPU timestamp/NVTX，先重放现有 MegaMoE 和 v76。
2. 固定同精度 routed core，构建 B0、B1、B2、B3、B5；先得到五个最大项。
3. 加 B4，验证 GPU ownership 是否真正缩短 ready->consumer-start，而不是只换 API。
4. 加 B6，确认小边界优化的累计价值。
5. 最后加 B7 tile-ready，重点测 rank-tail 和 polling/resource cost。
6. 把 MegaMoE core 放入 B0 和 B5/B7，完成 2 x 2 比较。
7. Req16/Req128 各五轮 paired E2E；最佳与对照再做 25 轮。
8. 每个关键候选保留 Nsys；仅对导致关键路径改变的 kernel 做 NCU set full。

## 10. 最终判断

当前最需要验证的不是“融合是否减少 kernel”，而是以下三个因果问题：

1. Huge 是否删除了 MegaMoE 黑盒输出与 TP/shared/mHC 之间的完整数据物化？
2. Huge 是否把 MegaMoE 的 bulk completion 改成了能让消费者更早启动的细粒度 ready？
3. Huge 是否让 shared、TP 和 mHC 中原本位于通信之后的工作真正进入了通信/计算重叠窗口，同时没有降低主 GEMM 的 SOL/MFU？

如果答案均为是，那么 Huge 理论上会比黑盒 MegaMoE 加外围算子更快，因为它优化的是新的关键路径，而不是单个 kernel。如果把 MegaMoE core 也接入相同的扩大边界后同样变快，则应把结论表述为：

> Huge/GRCC 的贡献是把高性能计算内核组织成更大的 GPU-resident 控制—通信图；MegaMoE 是可复用的 routed-core，而不是必须被替换的对手。

这比宣称“另一个 mega-kernel 更快”更准确，也更容易通过跨模型实验形成通用系统贡献。

## 11. 证据索引

- [Attention-DP4 优化进度和版本数据](D:/work/agent4kernel/reports/dsv4-attention-dp4-optimization-progress-20260812.md)
- [MegaMoE 与 Huge 超越机会分析](D:/work/agent4kernel/reports/megamoe-vs-huge-direct-speed-opportunity-analysis.md)
- [GPU 常驻控制通信链论文策略](D:/work/agent4kernel/reports/gpu-resident-control-communication-chain-paper-strategy.md)
- [Huge v76 Nsys](D:/work/temp_nsys_reports/best_huge_v76_attention_dp4_20260812/README.md)
- [MegaMoE Nsys](D:/work/temp_nsys_reports/native_megamoe_dp4_strict_20260812/README.md)
