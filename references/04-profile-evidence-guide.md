# Profile 证据与归因指南

本文件提供端到端 benchmark、NSys 和 NCU 的可选归因方法。它不是默认验证协议：是否采集 profiler、采集多少轮、如何晋级，都由用户在项目模板中定义。通常 profiler 用来解释机制，端点数据用来回答用户可见性能，但项目也可以选择更轻或更重的证据链。

## 1. 证据层级

| 等级 | 必要证据 | 能证明什么 | 不能证明什么 |
|---|---|---|---|
| A | 同语义交替 A/B、足够重复、正确性通过、matched NSys/NCU、原始样本和 SHA | 当前 workload 下可复现的端到端收益及主要机制 | 跨模型、跨 batch、跨硬件普适收益 |
| B | 用户协议要求的端点或 matched profiler 已完成，但缺一项严格对照 | 候选很可能有效，或局部机制成立 | 精确的单因素因果贡献 |
| C | microbenchmark、单 kernel NCU、单份 NSys 或阶段性端点 | 是否值得进入下一道门 | Serving 收益与可发布性 |
| D | 采集不完整、语义不一致、错误输出、fallback、死锁/OOM | 诊断或反例 | 任何性能晋升结论 |

这些等级只是可复用的描述标签，不要求项目使用。若采用，可分别标注 `performance_grade` 和 `attribution_grade`；端点差距可以是 A，而加速原因仍可能只有 B。

## 2. 一种可选证据链

1. 冻结合同：模型、权重、commit/diff、GPU/拓扑、并行策略、输入/输出长度、请求数、batch/Graph bucket、量化、通信后端和环境变量。
2. 证明执行路径：无 fallback、所有 rank 完整、实际 batch/route/Graph 与预期一致、无 queue/retraction/OOM。
3. 证明正确性：先过算子/边界测试，再比较完整输出；分类 token 用 exact match，logits/logprob 用误差和 cosine。
4. 运行无 profiler 的小门禁和正式 A/B。机器噪声大时交替或反序采样，保留全部原始值。
5. 对晋级或机制不清的候选采集 matched NSys。
6. 只对 NSys 指出的主导 kernel 或退化融合体运行 NCU Full。
7. 把端点、NSys、NCU 和源码差分放入同一候选记录；明确可归因与不可归因部分。

## 3. NSys 的职责

NSys回答“完整时间线发生了什么”：

- CUDA Graph 内外的 kernel、API、copy、sync 和空洞；
- 多 stream overlap、子图 envelope、GPU active union；
- NCCL/DeepEP 等通信的次数、持续时间、rank skew 和暴露区间；
- Host control 是否位于下一步 critical path；
- 边界扩大后是否减少物化、launch 或同步，是否产生新的资源竞争。

### 3.1 高质量采集检查项（按需选择）

- 捕获全部服务进程/rank。少 rank 的 trace 只能作为 D 级诊断证据。
- 用 NVTX/capture range 限定 steady window；排除模型加载、warmup、Graph capture 和 post-stop partial replay。
- 若目标是解释 CUDA Graph 内部机制，可启用 Graph node/kernel 可见性；不能展开 Graph 的 trace 仍可作为端点或 Host 侧诊断材料，但要标清其边界。
- 固定每个 `(device, graphNode)` 的完整 replay 数，并校验每个 replay 的 canonical node count。
- 导出 SQLite、分析脚本/SQL、统计 sidecar、服务日志、server args、commit/diff 和 SHA。
- 对 before/after 使用相同 NSys 版本、采集开关、步数和 workload；profiler-onset 的前 1–2 replay 单独报告敏感性，不静默删除原始最大值。

### 3.2 不要混淆四种时间

| 指标 | 定义 | 用途 | 风险 |
|---|---|---|---|
| kernel sum | 各 kernel duration 求和 | 工作量/类别占比 | overlap 时重复计时，不能当 critical path |
| active union | GPU 活动区间并集 | 实际忙碌下界 | 不包含依赖语义和跨 rank 完成条件 |
| subgraph envelope/span | 首个相关事件到最后事件 | 闭合子图 latency | 边界选错会包含无关工作 |
| endpoint | 用户可见 TTFT/TPOT/吞吐 | 最终晋升 | 单独不能解释原因 |

通信还要报告 `rank-max`、rank spread 和 exposed/exclusive time。`DeepEP-exclusive` 之类的 interval 差值只是可见机会下界，不等价于因果 critical path。

### 3.3 为什么常常值得分开核算 Graph 内外

GLM-5.2 exact-M16 的实证是一个典型反例：

- Native → Static 的端点中位吞吐：`6575.51 → 6760.81 tok/s`，`+2.818%`；
- Graph nodes/replay 均为 `3041`；
- Graph summed kernel：`20.560869 → 20.618786 ms/rank/step`，反而 `+0.282%`；
- metadata AllGather `808 → 0`，D2H `6456 → 800`，stream sync `8072 → 800`，event query `2424 → 0`。

因此收益来自 Graph 外 Host/control gap，而不是模型 kernel。只看 Graph 内 NCU 会得出错误结论。

## 4. NCU 的职责

NCU回答“一个已定位的 kernel 为什么快或慢”：

- duration、executed instructions、memory sectors/bytes、L1/L2/DRAM 行为；
- Tensor/compute/memory pipe 活动、SOL、warp stall reason；
- registers/thread、shared memory、spill、theoretical/achieved occupancy；
- CTA/grid 形状、eligible/active warps、barrier/scoreboard；
- 融合体内部是否因 live range、串行 phase、重复 load 或资源类别替换而退化。

可选采集清单：

1. 用准确生产 shape、dtype、layout、arch 和编译参数；小 shape 结论不能外推到大消息或大 batch。
2. 对同语义 before/after kernel 或闭合子图采集；若物理 partition 改变，比较整个等价子图，不能只挑最快的新 kernel。
3. 首轮可用定向 metric；当用户协议需要深入归因时，可为主导 kernel 补一次 `--set full`。
4. 记录 cubin/source SHA、kernel regex、launch ordinal、NCU 版本和命令。
5. NCU 会强烈扰动时间线；其 duration 用于内部归因，不用作 Serving 吞吐。

### 4.1 SOL 不等于有用效率

SOL回答硬件有多忙，不回答忙的是不是语义必需工作。对同语义计算，若有用 FLOPs 不变，可用：

```text
relative useful-MFU = T_before / T_after
```

只在模型、shape、精度和语义工作相同的前后实现中使用。非 GEMM 的 TopK、copy、通信和控制核使用 token/s、有效 bytes/s、有效 payload/s 或子图 makespan，不强行计算 MFU。

DSV4 C4 MQA Query 聚合示例：duration `723.168 → 455.616 us`，Compute SOL `86.08% → 61.13%`，但同语义相对 MFU 提高 `58.72%`。这是删除重复/无效硬件工作的高质量优化，不能因 SOL 降低而拒绝。

## 5. NSys 与 NCU 的联合判定

| 现象 | 解释 | 动作 |
|---|---|---|
| NCU 更快，NSys envelope 更短，端点赢 | 内部收益暴露到用户 | 晋级并扩 workload |
| NCU 更快，NSys/端点不变 | 工作被 overlap/slack 隐藏 | 记录后搁置，或寻找暴露边界 |
| kernel/launch 减少，NCU 融合体变慢 | 边界有潜力、物理实现差 | 视当前证据决定是否继续调 partition/资源 |
| SOL 上升但 useful-MFU/端点下降 | 虚假繁忙或资源类别替换 | 重构或回退物理融合 |
| NSys sum 降但 active union/span 不降 | 删除的是重叠工作 | 不声称端到端收益 |
| 端点赢但 matched NSys 无对应变化 | Host、采样窗口或噪声可能主导 | 复测并检查 Graph 外/API/OSRT |

## 6. 归因护栏

- 一次只改变一个主要因素；组合候选用最小消融链拆分边际收益。
- 不把 CUDA Graph、warmup、batch、通信模式或并行度变化算给某个 kernel 融合。
- 不把 cross-window 小差异当 paired 因果；低于噪声门槛的收益标为 `inconclusive`。
- 不用 incomplete rank trace 推导 NCCL/DeepEP 占比。
- 不用单个 kernel 的百分比直接推算 E2E；乘以其暴露占比并由端点复核。
- 不把 Graph 历史分支与后续 Eager 最佳做“只差 Graph 开关”的比较。
- 正确性、fallback、死锁、OOM 或 workload contract 的处理遵循用户协议；报告中应显式标记这些事件，避免把不可比数据写成同语义收益。

## 7. 冻结一个 profiler 证据包

需要固化 profiler 证据时，可采用下面的目录；没有采集的类型可以省略：

```text
candidates/<candidate-id>/
├── candidate.yaml
├── commands/                       # 可选：只保存复现命令或指针
├── profiles/
│   ├── nsys/<capture-id>/
│   │   ├── baseline-or-before.*
│   │   ├── candidate-or-after.*
│   │   └── analysis.{md,json,sql}
│   └── ncu/<capture-id>/
│       ├── baseline-or-before.ncu-rep
│       ├── candidate-or-after.ncu-rep
│       └── analysis.md
└── related-artifacts/              # 可选：小型日志、摘要或外部URI清单

experiments/<experiment-id>/experiment.yaml
decisions/<decision-id>/decision.yaml
experience/<experience-id>/
├── experience.yaml
└── conclusion.md
```

`candidates/` 不是实现源码副本：candidate.yaml 只拥有假设和改动意图，实现由 version manifest 中的源码 worktree、commit、patch 和 build identity 定位。Experiment 记录准确的 NSys/NCU capture 路径与观测；Decision 只引用 experiment ID；每个 Experience 条目只拥有一个结论，并引用相关 IR、Observation、Recipe、Primitive、candidate、version、experiment 和 decision ID，使结论能够追溯到具体证据而不复制事实。

Skill 内只收录小型分析文档和 catalog。大型二进制可保留在 Candidate 的 profile 目录或外部归档；使用外部归档时，在 experiment 记录中登记稳定路径/URI、SHA、workload 和关键指标。

## 8. 可复用查询和实证

- GLM Native Graph/host 分析与 SQL：`source-reports/glm52-native-m16-nsys-analysis.md`、`source-reports/glm52-native-m16-nsys-repro.sql`。
- Native → Static matched diff：`source-reports/glm52-native-vs-static-nsys.json`。
- Static → fused TopK matched diff：`source-reports/glm52-static-vs-topk-nsys.json`。
- DeepEP overlap/rank-tail/resource 分析：`source-reports/glm52-deepep-profile-analysis.md`、`source-reports/glm52-deepep-profile-repro.sql`。
- SOL/MFU 核算：`source-reports/fusion-benefit-sol-mfu-theory.md`。
