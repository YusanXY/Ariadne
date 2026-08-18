# 可迁移的端到端优化模式

这些模式来自 GLM-5.2 Decode 与 DeepSeek V4 Flash/Pro 的实际实验。数值只证明表中固定 workload；迁移时先形成候选，再重新验证，不能照搬参数或加速比。

## 1. 先建立严格的整层/大模块执行边界

**做法**

- 在上层框架保留显式 Native 与优化后端选择。
- 让 Server 与 standalone benchmark 使用同一 Worker/ModelRunner factory。
- 把 DecoderLayer 或目标大模块设为唯一分发边界，预绑定权重、workspace、stream、通信 handle 和压缩率/shape 专用状态。
- 每个 ForwardBatch 只生成一次 GPU descriptor，各层复用；不支持的配置直接报错，不静默 fallback。

**DSV4 实例**

整层 Huge baseline（m131）相对 Native：Req16 `1029.3 → 947.3 ms`，Req128 `8325.1 → 7611.7 ms`，约 `1.087×/1.094×`。该版本同时包含 executor、descriptor/workspace 复用和若干基础融合，故只能归因于“结构化接入组合”，不能把全部收益算给整层分发本身。

**适用边界**

适合上层 Python/Host 调度碎片化、跨算子资源无法共享的模型。整层边界不表示物理上只有一个 kernel；GEMM、attention、collective 和必要的全局同步仍可保持多个 partition。

## 2. 固定 workload 后静态化控制面

**做法**

- 对固定 DP route、local batch、Graph bucket 和 request count，预物化 scheduler/DP metadata。
- 将 active mask、长度、owner/epoch、token mapping 等留在 GPU；删除逐步 `.item()`、D2H、Host 拼接和 metadata collective。
- 保留采样/用户观测真正需要的最小 D2H，所有 fast path 均 fail-closed。

**GLM-5.2 exact-M16 实例**

| 指标 | Native | Static | 变化 |
|---|---:|---:|---:|
| N5 中位吞吐 | 6575.51 | 6760.81 tok/s | **+2.818%** |
| metadata AllGather | 808 | 0 | -100% |
| D2H copies | 6456 | 800 | -87.6% |
| `cudaMemcpyAsync` | 15296 | 8016 | -47.6% |
| stream sync | 8072 | 800 | -90.1% |
| event query | 2424 | 0 | -100% |
| Graph kernel sum | 20.560869 | 20.618786 ms/rank/step | **+0.282%** |

这是该历史实验中的 A 级端点与 matched NSys 证据：模型 Graph 没有变快，收益来自 Graph 外 Host/control gap 删除。证据范围限于 Req128、DP8、每 rank M16、Graph16、route `[16]×8`；迁移到动态 batch 时可另设 bucket、回退或拒绝，具体策略由项目定义。

## 3. 先消除跨卡重复计算，再优化单 kernel

**做法**

- 检查 attention/indexer/router 是否在每个 TP rank 重复处理全部 token/head/KV。
- 以 token/head/expert 所有权切分计算；通信只交换下游必需的压缩表示。
- 用 rank-local 正确性和全模型输出证明 shard/reduce 语义。

**DSV4 实例**

- C4 attention token-sharding（m131 → v5）在 Req128 将 sparse attention sum `6885.549 → 4123.815 ms`；即使 NCCL `5015.025 → 6739.590 ms`，GPU span 仍 `7212.482 → 6941.873 ms`。
- TP4 Indexer sharding（v21 → v22）使 Req16 `867.4 → 791.6 ms`、Req128 `6975.0 → 6327.4 ms`，分别约 `8.7%/9.3%` 时延下降，是该路径最大的单阶段收益。
- 全 ratio attention sharding（v24 → v28）继续使 Req16 `788.5 → 745.6 ms`、Req128 `6326.5 → 5971.3 ms`。

这些阶段改变计算分工与通信，不能仅用 kernel 数解释；跨窗口里程碑小差异需 matched A/B，数量级较大的重复计算删除则由 NSys family sum/span 支持。

## 4. Producer 直接生成 Consumer 所需表示

**做法**

- 合并 quant/layout/index/validity 等 producer epilogue，使其直接写 consumer layout。
- 删除 raw/page index、展开 tensor、重复 gather、layout convert 和中间 HBM round trip。
- 比较同语义闭合子图，而非只比较融合后的一个 kernel。

**DSV4 combined-only TopK 实例**

| 指标 | stable | combined-only | 变化 |
|---|---:|---:|---:|
| NCU duration | 2.313632 | 1.999104 ms | -13.59% |
| DRAM write | 1.0× | 0.385× | -61.50% |
| instructions | 1.711B | 1.678B | -1.9% |
| SM Busy | 61.52% | 69.81% | +8.29 pp |
| NSys TopK aggregate | 180.692 | 130.965 ms | -27.5% |
| Req16 endpoint | 957.7 | 948.7 ms | -0.94% |

局部 token 处理率提升远大于 E2E，因为该子图只占部分关键路径。正确表述是“物化删除在 TopK 子图和端点均可见”，不是“TopK 使整模型快 13.59%”。

## 5. 先压缩通信载荷，再减少通信 launch

**做法**

- 把跨卡交换移动到量化/投影后的窄表示；交换 FP8 payload 与 scale，而非 BF16/FP32 宽 tensor。
- 让下游直接消费 packed layout，避免接收后完整 unpack。
- 只有在 payload 和正确性稳定后，再用 direct GPU push/gather、NVLS 或 owner protocol 减少 Host/NCCL 编排。

**DSV4 实例**

- v6 → v8：attention 输出交换改为 FP8，Req128 SendRecv sum `1946.295 → 1540.088 ms`，GPU span下降 `71.678 ms`；endpoint `7292.3 → 7228.0 ms`。
- v8 → v9：WO_A 直接消费 packed FP8，只转置 scale，Req128 unpack `107.381 → 48.247 ms`；endpoint `7228.0 → 7219.3 ms`。
- v16 → v17：输出 AllGather 改 direct GPU push，Req128 `7028.8 → 7006.0 ms`。

多一个 pack/unpack kernel仍可能更快，因为关键量是暴露通信字节和 envelope，不是 launch 数。迁移到大消息时，建议按用户协议验证带宽；不要直接外推小消息 custom collective 的优势。

## 6. 跨模块直接消费 GPU 常驻状态

**做法**

- 使用 symmetric workspace、GPU owner/epoch/ready state，使 consumer 直接读 peer buffer。
- 将 bulk barrier 缩小为局部 ready，跳过 local quarter 或不必要的 self-copy。
- 在 producer/consumer 之间定义 forward-progress、memory ordering、stream 和生命周期合同。

**DSV4 实例**

- v29 → v30b：Sparse FlashMLA 直接读取对称 peer Q，删除显式 Q 汇聚；Req16 `740.8 → 706.2 ms`，Req128 `5944.8 → 5673.8 ms`。
- v30b → v39f：MoE owner 协议把 Host 中间 barrier 迁到 GPU；Req128 `5673.8 → 5664.0 ms`。收益小于结构跨度，说明 owner 协议更重要的价值是打开后续 overlap/融合空间。
- v70i → v70j：不增减 kernel，通过 workload-specific expert placement 将 Req128 GPU envelope `5064.063 → 5040.592 ms`，MoE barrier `1348.923 → 1275.294 ms`。

这是高风险模式。GPU wait 只有在 producer 能获得驻留资源时才安全；项目可在验证模板中选择死锁、OOM、Graph replay 和多 rank 正确性检查。

## 7. 把控制逻辑融入现有 Producer，但由 E2E 裁决

**GLM TopK producer 实例**

active-row mask 融入 router TopK 后：

- Graph nodes `3041 → 2966`；
- 独立 mask launch `60000 → 0`；
- producer+mask `0.363046 → 0.251312 ms/rank/step`，`-30.8%`；
- Graph summed kernel `-0.711%`，active union `-0.360%`；
- 但正式 N5 `6760.81 → 6751.41 tok/s`，`-0.139%`。

因此它是“结构有效、端点未晋级”的历史模式：保留融合边界和证据，视需要尝试内部调优；该实验多轮仍不胜，所以运行时保持关闭。不要把 launch 删除自动视为收益。

## 8. 资源感知的通信/计算 overlap 搜索

**做法**

- NSys 先测通信 exclusive time、与 GEMM/attention overlap、rank-max 和 rank spread。
- 从 registers、shared memory、threads/CTA 推导 residency 上界和结构覆盖率。
- 用多个 grid/CTA partition 候选做 A/B；NCU验证 achieved occupancy、stall、spill、SM active 和带宽。
- dispatch 与 combine 分开调，不能假定同一 grid 同时最优。

**GLM DeepEP 证据**

- DeepEP active约 `3.9–4.0 ms/rank/step`；其中约 `2.87–2.97 ms` 不与非 DeepEP kernel重叠。
- dispatch几乎总与 GEMM 部分重叠，combine与 GEMM/attention 的测得 overlap 为零。
- B300 有148 SM；grid128、1024-thread CTA由于寄存器/共享内存至多1 CTA/SM，仅覆盖 `86.49%` SM。
- dispatch CTA使用61440 registers/block；combine使用55296 registers和204288 B dynamic shared memory，均限制共驻留。

这些数据只建立“资源竞争 + under-coverage”的双向假设，尚未证明 D96/D64/D48 更快。是否考察端点、rank-tail、DeepEP p95 或 Graph active-union，以及相应门槛，应写入用户定义的验证协议。

## 9. 融合后继续做内部 MFU/SOL 调优

边界扩大后不要立刻因首次回退而撤销。先拆解：

```text
observed gain = structural saving - implementation penalty
```

结构 saving 包括可删除的物化、通信字节、冗余计算、Host 控制和暴露同步；implementation penalty 包括更长 live range、寄存器/共享内存、串行 phase、低 occupancy、额外 instruction/load 和 overlap 损失。

对结构上有潜力但首版回退的候选，可以快速尝试不同物理 partition，并按需要补 NCU、NSys 或 E2E。尝试数量和停止条件由 Agent 结合用户协议、资源和证据决定；不要让本参考文档变成固定预算。

## 10. 按 workload 显式专门化

- batch/request 数、token 数、Graph bucket、expert distribution 不同时，可以维护多个明确 preset。
- DSV4 Req16 与 Req128 最终分别使用 v70h identity 和 v70j layer42 swap5；不在运行时猜测或自动 fallback。
- 专门化可用显式 gate 选择，并在项目模板中记录不支持 shape/config 的处理方式以及每个 preset 所采用的验证证据。

## 11. 常用搜索循环（非强制顺序）

下面是一种高效启发式，Agent 可以跳步、回访或并行探索：

1. 扩大合法优化边界、GPU 本地化控制/通信；
2. 删除边界上的物化、宽通信和 bulk sync；
3. 用 NCU 优化融合体内部 MFU/SOL、partition 和资源；
4. 用 NSys 与端点验证关键路径；
5. 接受、继续孵化或回退，并把证据写回搜索图。

详细来源见 `source-reports/index.md` 与 `evidence-catalog.yaml`。
