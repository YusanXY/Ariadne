# 融合收益核算：基于 SOL、MFU 与关键路径的定量分析理论

> 理论设计稿 v1  
> 英文暂名：Fusion Benefit Accounting，FBA  
> 更新日期：2026-08-14  
> 适用对象：单 GPU kernel、跨 kernel 融合子图、GPU 控制—计算—通信链以及多 rank 推理阶段

## 0. 目标与核心主张

控制—计算—通信时序依赖图（C3-TDG）已经能够回答：

- 融合边界从哪里移动到了哪里；
- Host Load/Launch、GPU metadata、Producer 和 Consumer 的依赖如何变化；
- 哪个 tensor 被写入哪个 rank 的哪个 slot；
- 哪些控制和通信阶段获得了新的并行窗口；
- 哪些等待可能阻塞 Producer 前进。

所有权—资源超图演算（ORHC）进一步回答：

- 图重写是否保持语义、所有权、可见性和前进性；
- 融合后 register、shared memory、CTA residency 和跨 rank slot 是否合法；
- 一个候选是否仍属于允许搜索的实现空间。

但这两层还不能自动判断一次融合是否值得。一个边界被删除，只说明搜索空间发生了变化，不说明融合后的实现一定更快。本文增加第三层：**融合收益核算 FBA**。

FBA 的核心主张是：

> 融合评价的对象不是单个新 kernel，而是融合前后具有相同外部语义的完整子图；评价指标不是 kernel 数或 SOL 单值，而是“语义有用工作、实际硬件工作、资源饱和度、关键路径暴露量和结构下界”的联合变化。

本文重点解决五个问题：

1. 为什么 SOL 上升不一定代表融合有效；
2. 为什么 Tensor Core 利用率下降时，真实 MFU 仍可能上升；
3. 如何把 Host、通信、物化、冗余计算和并行损失核算到同一子图；
4. 如何区分“融合边界是好的，但当前 CUDA 实现不好”和“这个边界本身没有潜力”；
5. 如何把上述指标变成 Agent 可执行的候选排序、孵化和回退规则。

---

## 1. FBA 在现有理论中的位置

三层理论各自负责不同问题：

| 层次 | 输入 | 主要问题 | 输出 |
|---|---|---|---|
| C3-TDG | Host、控制、计算、通信节点和时间依赖 | 执行顺序如何变化，哪里出现并行窗口 | 融合前后时序图、关键路径、slot wait |
| ORHC | 语义、所有权、资源和协议约束 | 图重写是否合法，能否安全执行并前进 | 合法候选空间、资源需求、前进性证明 |
| FBA | 合法的前后子图、NCU、Nsys 和端到端数据 | 融合是否真正提高有用工作效率 | 收益分解、融合分类、继续调优或回退决策 |

三层关系可以写成：

```text
模型语义
   ↓
C3-TDG：描述边界与时间依赖
   ↓
ORHC：过滤语义、所有权和前进性非法候选
   ↓
FBA：比较同语义子图的结构潜力与实测收益
   ↓
Agent：继续内部优化、改变 partition，或回退物理融合
```

FBA 不替代 NCU、Nsys 或 benchmark。它规定这些测量应当如何对齐、如何解释以及如何形成可复用的判断。

---

## 2. 基本对象：同语义融合子图

### 2.1 不比较单 kernel，比较闭合子图

设融合前的子图为 `S0`，融合后的子图为 `S1`。二者必须具有相同的外部输入、外部输出和可观察副作用：

$$
\Phi(S_0)=\Phi(S_1).
$$

这里 `Φ` 包括：

- 输出 tensor 的语义、shape、dtype 和布局契约；
- KV cache、slot、epoch、ready/done 等副作用；
- reduction 顺序允许的数值误差；
- 对每个 rank 可观察的通信结果；
- workload 支持范围和 fail-closed 条件。

例如比较 FlashMLA 与 WO_A 前处理融合时，融合前时间不能只取 FlashMLA kernel，必须包含被融合进去的 inverse-RoPE、quant 和布局 kernel。否则会把被吸收算子的工作错误地当成新增成本。

### 2.2 子图时间采用 envelope，不采用 kernel 时间之和

设子图内节点集合为 `V(S)`，节点 `v` 的开始和结束时间分别为 `a(v)`、`b(v)`。子图实测时间定义为：

$$
T(S)=\max_{v\in V(S)}b(v)-\min_{v\in V(S)}a(v).
$$

这一定义自动保留跨 stream、跨 rank 和通信—计算重叠。若把所有 kernel duration 简单求和，会把原本重叠的工作重复计时，从而错误评价融合。

对于端到端测试，`T(S)` 可以替换为层级 makespan、GPU capture span 或 `last_ttft`，但同一张表中必须保持口径一致。

### 2.3 固定比较域

所有定量比较必须固定：

```text
模型与权重
输入 token 与 cache 状态
每请求 new/cached 语义
batch/request 数
TP/EP/DP/PP 拓扑
GPU 型号与频率策略
dtype/quantization
CUDA Graph 或 Eager 模式
warm-up 与计时边界
```

B200 与 B300 的绝对 SOL 不进入同一个差值；不同精度的 MoE 也不能用 MFU 单值直接归因于融合。

---

## 3. 三种工作量：语义工作、执行工作和暴露工作

融合收益分析最容易混淆的是“模型要求做什么”“硬件实际做了什么”和“什么工作真正暴露在关键路径上”。FBA 将其拆成三层。

### 3.1 语义有用工作

对资源 `r`，记语义不可缺少的有用工作为：

$$
D_r^u.
$$

常见资源及单位为：

| 资源 `r` | 有用工作 | 单位示例 |
|---|---|---|
| Tensor Core | 模型语义要求的矩阵乘加 | FLOP |
| SIMT | 必要的 norm、activation、top-k、控制计算 | operation 或 instruction-equivalent |
| HBM/L2 | 在给定 fast-memory 容量下不可避免的数据移动 | byte |
| NVLink/NIC | 消费者必须获得的有效 payload | byte |
| Host | 无法预绑定或 GPU 本地化的必要控制 | critical CPU time |
| Slot/control | 必须发生的 ready/done/credit 状态转换 | transaction |

同一语义的 `S0/S1` 通常具有相同的模型 FLOPs，但不一定具有相同的最低内存和通信字节数，因为布局、所有权和切分变化会改变不可避免的数据移动边界。

### 3.2 实际执行工作

硬件实际处理的工作记为：

$$
D_r^x.
$$

它包括：

- tile padding 和无效 Tensor Core 行列；
- 重复 KV traversal、重复 projection 或重复 AllGather；
- 中间 tensor 的 write/read；
- layout conversion、pack/unpack 和 copy；
- local-memory spill、额外 barrier 和轮询指令；
- 因融合而增加的 control、mask、validity 和地址计算；
- 实际跨 NVLink/NIC 传输的 padded 或宽表示 payload。

定义资源冗余系数：

$$
\kappa_r=\frac{D_r^x}{D_r^u},
\qquad \kappa_r\ge 1.
$$

定义有用工作转换率：

$$
\chi_r=\frac{D_r^u}{D_r^x}=\frac{1}{\kappa_r}.
$$

`χr` 越高，硬件执行的工作越接近语义真正需要的工作。

### 3.3 关键路径暴露工作

即使某项工作实际执行了，也可能被其他工作隐藏。记资源 `r` 对最终 makespan 的暴露时间为：

$$
E_r.
$$

例如：

- NVLink 传输耗时 1 ms，但其中 0.8 ms 与 shared expert GEMM 重叠，则通信暴露量接近 0.2 ms；
- Host 连续提前 enqueue 了十个 kernel，则十次 launch 存在但未必产生十倍关键路径开销；
- 一个 persistent Consumer 在 slot 未 ready 时占据 CTA，等待时间不但暴露，还会延长 Producer；
- 被 alt stream 完全隐藏的 shared expert，继续缩短它不一定降低 TTFT。

因此融合的最终目标不是最小化 `Dxr` 或最大化 SOL，而是减少关键路径上的暴露成本，并避免因资源竞争产生新的暴露成本。

---

## 4. SOL、HFU 与 MFU 的统一解释

### 4.1 SOL 衡量资源饱和，不衡量工作是否有用

设资源 `r` 的峰值服务能力为 `Cr`。理想化地，NCU SOL 可以理解为实际执行工作对资源容量的占用：

$$
s_r\approx\frac{D_r^x}{C_rT}.
$$

实际 NCU 的 Compute Throughput、Memory Throughput 和各 pipe active 指标由硬件计数器定义，不一定与上式严格相等，但这一近似足以解释其含义：

> SOL 回答“某种硬件资源有多忙”，不回答“忙的工作有多少是模型真正需要的”。

因此下列情况都可能提高 SOL：

- 有用计算增加；
- padding 或重复计算增加；
- 用大量 scalar FMA 替代更高效的 Tensor Core；
- spill 和额外内存访问使 HBM 更忙；
- persistent wait 使 issue/CTA 资源长期占用。

### 4.2 Generalized Useful Utilization

定义资源 `r` 的广义有用利用率：

$$
u_r=\frac{D_r^u}{C_rT}.
$$

由前述定义可得：

$$
u_r=\chi_r\,s_r.
$$

这是 FBA 的核心关系：

```text
广义有用利用率 = 有用工作转换率 × 硬件资源饱和度
```

它解释了为什么不能只优化 SOL：

- `sr` 上升但 `χr` 大幅下降，有用利用率仍会下降；
- 删除 padding、重复加载或无效 Tensor 操作后，`χr` 上升，即使 `sr` 下降，`ur` 仍可能上升；
- 对 memory/communication kernel，`ur` 可以分别解释为语义有效字节利用率和有效 payload 利用率。

### 4.3 HFU 与 MFU

对单一计算精度，硬件 FLOP 利用率可近似写为：

$$
\mathrm{HFU}=\frac{F^x}{P_{peak}T}.
$$

模型 FLOP 利用率为：

$$
\mathrm{MFU}=\frac{F^u}{P_{peak}T}.
$$

二者关系为：

$$
\mathrm{MFU}=\chi_F\,\mathrm{HFU}.
$$

Tensor Pipe Active 更接近 HFU 的硬件活动代理，而不是 MFU。若一个 kernel 删除了大量无效 Tensor tile，Tensor Pipe Active 可能下降，但 `χF` 和 MFU 可以显著提高。

### 4.4 混合精度的归一化 MFU

模型层可能同时包含 FP8、FP4、BF16、TF32 和 SIMT 工作。不同精度不能直接把 FLOP 相加后除以一个峰值。对计算精度集合 `P`，定义归一化有用计算时间：

$$
Q_c^u=\sum_{p\in P}\frac{F_p^u}{P_p}.
$$

混合精度有用计算利用率为：

$$
\mathrm{MFU}_{mix}=\frac{Q_c^u}{T}.
$$

该指标仍不能覆盖通信、Host 和等待，因此只能作为整链评价的一部分。

### 4.5 同语义实现的相对 MFU

当 `S0/S1` 在同一设备上执行完全相同的有用模型 FLOPs时：

$$
\frac{\mathrm{MFU}_1}{\mathrm{MFU}_0}=\frac{T_0}{T_1}.
$$

这允许在缺少绝对峰值或精确 FLOP 计数时，可靠报告相对 MFU。它不允许跨模型、跨精度或跨语义 workload 直接比较。

---

## 5. SOL—有用利用率四象限

对同一资源，比较融合前后的 `SOL` 与广义有用利用率 `u`：

| SOL变化 | 有用利用率变化 | 解释 | 典型动作 |
|---|---|---|---|
| 上升 | 上升 | 更充分使用瓶颈资源，并提高有用工作吞吐 | 优先保留，进入端到端验证 |
| 下降 | 上升 | 删除 padding、重复工作或无效硬件活动 | 通常是高质量优化，不应因 SOL 下降而拒绝 |
| 上升 | 下降 | 硬件更忙，但忙于冗余、spill、scalar 替代或资源争用 | 高风险“虚假繁忙”，检查 `χ` 和指令构成 |
| 下降 | 下降 | occupancy、依赖链、串行 phase 或访存效率恶化 | 优化融合体内部；多轮无果后改变 partition |

对 Tensor Core 核，`u` 可以取 MFU；对 TopK、copy、NVLS 或控制核，应使用 tokens/s、有效 bytes/s、有效 payload/s 或子图 makespan，而不是强行计算 MFU。

---

## 6. 融合收益的精确分解

### 6.1 结构下界

对一个合法子图 `S`，定义其资源与依赖乐观下界：

$$
T_{LB}(S)=\max\left(
CP_{min}(S),
\max_r\frac{D_r^{min}(S)}{C_r},
\max_q\frac{B_q^{min}(S)}{BW_q}
\right).
$$

其中：

- `CPmin`：在保持必要依赖时的最短关键路径；
- `Drmin`：给定语义、布局和 fast-memory 容量后的最低资源需求；
- `Bqmin/BWq`：跨拓扑 cut 的最低通信时间。

融合能够通过以下方式降低 `TLB`：

- 删除中间 tensor 的 write/read；
- 减少通信 payload 或 collective 次数；
- 把 bulk-ready 改成 tile-ready，缩短依赖关键路径；
- 让 Producer 直接生成 Consumer 布局；
- 删除 Host 必须介入的同步点；
- 允许原先不可表达的共享加载、TMEM/SMEM 复用和通信—计算流水。

单纯减少 kernel launch 但没有进入关键路径时，可能不会改变 `TLB`。

### 6.2 实现差距

定义候选实现相对其下界的实现差距：

$$
G_{impl}(S)=T(S)-T_{LB}(S).
$$

实现差距来自：

- tile、warp、CTA 分工不佳；
- register 和 shared memory 限制 occupancy；
- barrier、scoreboard 和长依赖链；
- load imbalance 和 routed-expert skew；
- 过早驻留的等待者；
- 融合后丢失跨 stream overlap；
- launch、driver、descriptor 和 allocator 开销；
- 实际带宽、cache 和 Tensor pipeline 未达到下界假设。

### 6.3 观测收益的恒等分解

融合前后观测收益为：

$$
\Delta T=T(S_0)-T(S_1).
$$

将实际时间拆成下界与实现差距，可得：

$$
\Delta T=
\left[T_{LB}(S_0)-T_{LB}(S_1)\right]
+
\left[G_{impl}(S_0)-G_{impl}(S_1)\right].
$$

定义结构收益：

$$
P_{struct}=T_{LB}(S_0)-T_{LB}(S_1).
$$

定义实现收益：

$$
P_{impl}=G_{impl}(S_0)-G_{impl}(S_1).
$$

于是：

$$
\Delta T=P_{struct}+P_{impl}.
$$

这是区分“边界好不好”和“当前实现好不好”的关键。

### 6.4 四类融合状态

| 结构收益 `Pstruct` | 实现收益 `Pimpl` | 状态 | 决策 |
|---:|---:|---|---|
| 正 | 正 | 结构和实现都改善 | 强融合候选，进入正式 E2E |
| 正 | 负 | 边界有潜力，当前实现损失效率 | 分配 incubation budget 优化融合体内部 |
| 非正 | 正 | 主要是 schedule/实现优化，不是边界带来的新下界 | 可以保留，但不要把收益宣传成结构融合贡献 |
| 非正 | 负 | 边界和实现均无收益 | 回退或改变物理 partition |

### 6.5 潜力捕获率

若融合后的下界低于当前基线时间，定义最大可恢复空间：

$$
H_{max}=T(S_0)-T_{LB}(S_1).
$$

定义潜力捕获率：

$$
R_{cap}=\frac{T(S_0)-T(S_1)}{H_{max}}.
$$

解释如下：

- `Rcap < 0`：当前实现比基线更慢；
- `Rcap = 0`：扩大边界但尚未兑现收益；
- `0 < Rcap < 1`：捕获了部分结构与实现空间；
- `Rcap` 接近 1：已经接近融合子图下界。

`Rcap` 只在下界可信且同语义时使用，不应由粗糙 Roofline 数字伪造高精度结论。

---

## 7. 融合机会空间的预量化

在写 CUDA 之前，先为候选边界计算机会向量：

$$
O_F=\langle
B_e,N_e,L_e,W_o,R_u,A_g
\rangle.
$$

各分量为：

| 分量 | 含义 | 获取方式 |
|---|---|---|
| `Be` | 可删除的 HBM/L2 中间物化字节 | tensor shape、dtype、Nsys memory、NCU sectors |
| `Ne` | 可删除或压缩的 NVLink/NIC payload | collective size、slot payload、拓扑 cut |
| `Le` | 可删除且暴露在关键路径的 Host/launch/control 时间 | Nsys CUDA API、launch edge slack |
| `Wo` | 新增可利用 overlap 窗口 | C3-TDG release time 与 rank/stream 时间线 |
| `Ru` | 可在 register/SMEM/TMEM/L2 中复用的数据量 | producer-consumer tile 和 working set |
| `Ag` | 可提前的 Consumer release time | bulk-ready 与 tile-ready 的差值 |

同时计算风险向量：

$$
C_F=\langle
R_g,S_m,O_c,S_p,L_p,F_r
\rangle.
$$

| 分量 | 含义 |
|---|---|
| `Rg` | register 增量及 live range 扩张 |
| `Sm` | shared memory/TMEM 增量 |
| `Oc` | occupancy 或可驻留 CTA 损失 |
| `Sp` | 新增串行 phase、barrier 和长依赖链 |
| `Lp` | 因合并 kernel 丢失的跨 stream/跨 rank overlap |
| `Fr` | forward-progress、slot backpressure 和死锁风险 |

机会向量大并不保证成功，但机会向量接近零而风险向量很大时，不应优先投入物理融合。

### 7.1 可删除字节必须乘以暴露系数

若中间 tensor 大部分命中 L2，或者读写完全隐藏在其他计算后面，删除它不会产生按 HBM 峰值估算的全部收益。定义暴露系数：

$$
\epsilon_r=\frac{E_r}{T_r^{iso}},
\qquad 0\le\epsilon_r\le1.
$$

只有 `εr` 较高的工作，删除后才容易转化成关键路径收益。

因此不能使用：

```text
删除字节 / HBM峰值带宽 = 必然节省时间
```

而应将删除后的图放回资源受限调度器，重新计算 `TLB` 和 makespan。

### 7.2 Host launch 也必须计算 slack

设 GPU 数据依赖允许节点 `v` 启动的最早时间为 `Rdev(v)`，Host 实际提交使其可启动的时间为 `Rhost(v)`。Host 暴露延迟为：

$$
E_H(v)=\max\left(0,R_{host}(v)-R_{dev}(v)\right).
$$

删除一个 Host launch，最多只能回收它在关键路径上的 `EH`，不能把全部 CUDA API duration 都当成 GPU 时延收益。

### 7.3 通信收益必须区分 payload、带宽和暴露量

通信优化至少有三个不同维度：

1. payload 变小；
2. 实际带宽变高；
3. 更多通信被有用计算隐藏。

定义通信隐藏率：

$$
H_N=1-\frac{E_N}{T_N^{iso}}.
$$

`HN` 上升表示通信暴露量下降。若 payload 不变但 `HN` 上升，收益来自 overlap；若 `HN` 不变但通信时间下降，收益来自 payload 或带宽；二者应分别报告。

---

## 8. 什么是“有效融合”和“好的融合”

### 8.1 合法融合

首先必须满足硬约束：

```text
语义等价
数值误差在契约内
所有权和可见性正确
slot 复用安全
跨 rank 结果一致
无 forward-progress 风险
strict workload gate 成立
```

不满足这些条件的候选不进入性能讨论。

### 8.2 有效融合

对目标 workload `w`，定义时延收益率：

$$
g_w=1-\frac{T_1(w)}{T_0(w)}.
$$

一次融合在目标 workload 上“有效”，要求：

1. 配对测试的收益下置信界超过环境噪声；
2. 子图 envelope 和端到端关键路径均不回退；
3. 收益不是由 workload、精度或支持语义变化伪造；
4. 不以新的同步、死锁、显著 workspace 或尾延迟风险换取中位数小收益。

推荐使用五次以上交替 A/B，并报告 paired win rate、median、CV 和 bootstrap confidence interval。机器抖动较大时，不能只比较两个独立中位数。

### 8.3 结构上好的融合

若：

$$
P_{struct}>0,
$$

则融合降低了同语义子图的理论下界，称为“结构上好”。它可能暂时没有跑赢，因为 `Pimpl` 为负，但值得在固定预算内继续优化融合体内部。

### 8.4 实现上好的融合

若：

$$
P_{impl}>0,
$$

则实现更接近自身下界，称为“实现上好”。这可能来自更合理的 tile、occupancy、vectorization、pipeline、stream 或 cache 策略。

### 8.5 部署上好的融合

部署上好的融合必须同时满足：

- 对目标 workload 的收益具有统计稳定性；
- 在延迟、吞吐、workspace、精度、Host 占用和尾延迟上 Pareto 不劣；
- 支持范围明确，非法输入立即报错；
- Nsys 能确认关键路径缩短，而不仅是 kernel 数减少；
- NCU 能解释瓶颈资源或有用工作转换率的变化；
- 结果能由固定代码、命令、profile 和输入复现。

### 8.6 融合质量等级

| 等级 | 判定 | 含义 |
|---|---|---|
| A | `Pstruct>0`、`Pimpl>0`、E2E稳定获益 | 结构和实现都优秀 |
| B | `Pstruct>0`、当前 E2E获益，但仍有较大实现差距 | 有效且有继续优化空间 |
| C | `Pstruct>0`、当前实现回退 | 有潜力的未成熟融合，限额孵化 |
| D | 只有 `Pimpl>0` | 有价值的内部实现优化，不宣称边界贡献 |
| E | SOL上升但有用利用率或关键路径下降 | 虚假繁忙，应重新设计 |
| F | 无结构潜力且实测回退，或违反合法性 | 回退 |

---

## 9. 收益归因：避免把组合变化全部算给“融合”

真实候选经常同时包含：

```text
删除中间 tensor
改变通信 dtype
调整 tile/block
移动 control 到 GPU
改变 stream
改变 reduction 顺序
修改专家布局
```

若一次提交同时改变所有因素，仅能证明“组合版本更快”，不能证明融合边界本身贡献多少。

### 9.1 最小消融链

推荐至少构造：

| 版本 | 边界 | 内部 schedule | 用途 |
|---|---|---|---|
| A | 原边界 | 原实现 | 基线 |
| B | 新逻辑边界、仍保留多 kernel | 尽量复用原实现 | 估计 ownership/Host/物化变化 |
| C | 新边界、物理融合 | 朴素内部实现 | 测量首次物理融合的资源损失 |
| D | 新边界、物理或 composite 实现 | 优化后的内部 schedule | 最终候选 |

这四点可以区分：

- 逻辑融合收益；
- 物理融合首次代价；
- 融合体内部优化回收量；
- 最终端到端净收益。

### 9.2 边际收益

对变换集合 `X` 和新增动作 `i`，定义边际收益：

$$
M_i(X)=T(X)-T(X\cup\{i\}).
$$

边际收益依赖动作顺序。例如只有在 direct-write 已经建立后，删除 gather kernel 才可能成立。预算允许时，应改变动作顺序重复测量或采用 Shapley-style 归因，而不是把最终总收益平均分摊。

### 9.3 结构收益与工程收益分别报告

报告中建议分别列出：

```text
结构收益：删除多少物化、payload、bulk barrier、Host critical edge
内部收益：tile、vectorization、occupancy、cache、pipeline 改善
调度收益：release time、overlap、rank skew、slot wait 改善
净收益：子图 envelope 与端到端 TTFT
```

---

## 10. Profile 指标映射

### 10.1 NCU：融合体内部

| 问题 | 主要指标 |
|---|---|
| Tensor 计算是否饱和 | Compute SOL、Tensor Pipe Active、Tensor Memory、UTC*MMA |
| 是否删除无效计算 | executed instructions、Tensor operations、padding、同语义相对 MFU |
| 是否受 HBM/L2 限制 | Memory/DRAM/L2 SOL、bytes、sector、hit rate |
| 融合是否增加资源压力 | registers/thread、SMEM、theoretical/achieved occupancy、waves/SM |
| 是否出现依赖链 | No Eligible、Long Scoreboard、Barrier、Wait、eligible warps |
| 是否出现 spill/非合并访问 | local-memory spill、excessive sectors、coalescing |
| 是否改变并行粒度 | grid/block/cluster、active CTA、tail imbalance |

NCU 只描述被捕获 kernel 的隔离行为。跨 stream overlap、Host 暴露、跨 rank 同步和完整关键路径必须由 Nsys 或端到端数据补充。

### 10.2 Nsys：子图与整链

| 问题 | 主要指标 |
|---|---|
| 子图是否缩短 | NVTX envelope、GPU capture span、critical sequence |
| Host 是否成为瓶颈 | CUDA API、launch gap、CPU scheduling、GPU idle gap |
| 通信是否真正隐藏 | compute/communication interval overlap、exposed NCCL/NVLS span |
| kernel 数减少是否有意义 | launch count 与关键路径同时观察 |
| stream 是否并行 | main/alt stream 相交区间、fork/join 等待 |
| rank 是否互相阻塞 | rank-specific ready、barrier、slot acquire 和 skew |
| CUDA Graph 是否改变结论 | Graph node trace 内部 kernel 与 Eager 对照 |

### 10.3 端到端：最终晋升

必须报告：

- TTFT/TPOT 或目标业务时延；
- request 数、每请求 new/cached token；
- output 与精度；
- 五轮以上原始样本、median、CV、paired win rate；
- 吞吐与显存；
- Native、逻辑融合、物理融合和最佳内部实现。

---

## 11. DSV4 历史证据代入

下面的数据只在各自同 GPU、同 workload 的配对组内比较。

### 11.1 C4 MQA Query 聚合：SOL 下降但 MFU 上升

变换：单 Query 调度变为四个相邻 Query 共用一次 KV traversal，并进入更合适的 Tensor Core tile。

| 指标 | 原实现 | 聚合实现 |
|---|---:|---:|
| NCU duration | 723.168 us | 455.616 us |
| Compute SOL | 86.08% | 61.13% |
| Memory SOL | 50.87% | 65.64% |
| Tensor Pipe Active | 77.08% | 54.61% |
| executed instructions | 279.790M | 224.257M |

同一语义的有用 FLOPs不变，因此：

$$
\frac{\mathrm{MFU}_1}{\mathrm{MFU}_0}=\frac{723.168}{455.616}=1.5872.
$$

相对 MFU 提高 58.72%，即使 Compute SOL 和 Tensor Pipe Active 均下降。原因是 Query 聚合提高了 `χF`：减少重复 KV 服务、padding 和硬件执行工作。

分类：`SOL下降、有用利用率上升`，属于高质量工作消除型优化。

### 11.2 TopK combined-only：物化删除转化为有效收益

变换：TopK epilogue 直接生成 combined indices，删除 page/raw 中间输出与后续 gather。

| 指标 | Stable | Combined-only |
|---|---:|---:|
| NCU duration | 2.313632 ms | 1.999104 ms |
| Compute SOL | 61.52% | 69.81% |
| Memory SOL | 49.26% | 49.66% |
| DRAM write | 415.46 MB | 159.95 MB |
| No Eligible | 38.30% | 29.99% |

该 kernel 不是主要模型 GEMM，不应报告 MFU。可以报告同语义 token 处理率提高 15.73%，并将收益归因于：

- `χHBM` 提高；
- 中间写回减少 61.50%；
- 指令与 local spill 减少；
- 子图关键路径缩短。

分类：SOL 与广义有用利用率同时提高，属于有效的边界消除。

### 11.3 FlashMLA + WO_A 前处理：结构有机会，物理融合实现失败

融合前为两个 kernel，融合后把 inverse-RoPE、quant/layout 工作并入 attention kernel。

| 指标 | 两核 envelope | 最佳融合候选 |
|---|---:|---:|
| NCU duration | 316.672 us | 340.704 us |
| 加权 Compute SOL | 51.61% | 43.09% |
| 加权 Memory SOL | 29.57% | 24.92% |
| 加权 Tensor Pipe Active | 30.75% | 28.53% |

相对有用 MFU 变化为：

$$
\frac{\mathrm{MFU}_1}{\mathrm{MFU}_0}-1=
\frac{316.672}{340.704}-1=-7.05\%.
$$

融合删除了一个 launch 和显式边界，但 attention 主体的 live range、控制和 epilogue 工作扩大，导致 `χ` 与 SOL 同时下降。多轮 v1–v5 仍未回收损失，因此最终应保留逻辑融合优化域，但恢复更合适的物理 partition。

分类：首次属于“结构潜力为正、实现收益为负”；多轮内部优化后仍不胜，拒绝当前物理融合。

### 11.4 Sparse validity producer fusion：Producer 临界路径被污染

| 指标 | v48c | v74 producer+validity |
|---|---:|---:|
| NCU duration | 1.9088 ms | 约 2.02 ms |
| Compute SOL | 45.59% | 42.99% |
| Memory SOL | 31.11% | 29.76% |
| registers/thread | 120 | 124 |
| achieved occupancy | 13.23% | 12.50% |

validity/mask 工作进入 TMA Producer 的关键 phase，增加指令与寄存器，并没有被原等待窗口隐藏。融合后的工作吞吐约下降 5.5%。

分类：SOL 与有用利用率均下降，属于资源压力和串行 phase 扩大型回退。

### 11.5 mHC post + prenorm scalar fusion：SOL 上升也可能是虚假繁忙

原生产序列使用 Tensor Core projection，约 1.38 ms；scalar 融合核为 5.786 ms：

| 指标 | scalar 融合核 |
|---|---:|
| Compute SOL | 55.42% |
| Memory SOL | 73.69% |
| registers/thread | 247 |
| achieved occupancy | 12.44% |
| No Eligible | 68.12% |

虽然融合核的 SOL 并不低，但它使用 scalar FP32 FMA 替代 Tensor Core projection。相同有用工作下，相对 MFU 仅约为原实现的 23.85%，下降约 76.15%。

分类：`SOL较高、有用利用率显著下降`，属于典型虚假繁忙。

### 11.6 owner-post 内部优化：融合后仍需继续调资源效率

| 指标 | v48c | v56 LB4 |
|---|---:|---:|
| NCU duration | 792.00 us | 671.68 us |
| Compute SOL | 31.03% | 37.25% |
| Memory SOL | 72.25% | 85.18% |

融合边界不变，通过 4-CTA launch bounds 和驻留性调优，使实现差距下降。该收益属于 `Pimpl`，不能再次记作新的结构融合收益。

分类：实现上好的内部优化。

### 11.7 v76 → v77b：kernel 数下降不等于融合有效

v77b 将 exact TopK6、epoch、NVLS、shared add 和 mHC post 物理融合：

| 指标 | v76 分离实现 | v77b cooperative 融合 |
|---|---:|---:|
| Req128 kernel 数 | 40,984 | 40,712 |
| 对应阶段累计时间 | 2529.196 ms | 2754.567 ms |
| GPU capture span | 3754.482 ms | 3815.314 ms |

kernel 数减少 272，但融合阶段增加 8.91%，端到端 capture span 增加 1.62%。当前没有同组 Full NCU，因此不能编造 SOL 变化；Nsys 已足以证明关键路径回退。

其原因是：

- 592 CTA cooperative kernel 中 TopK phase 串行 token 分工过重；
- 合并后丢失独立 kernel 的最优 grid/执行形态；
- persistent/cooperative residency 与 shared producer 发生资源耦合；
- 后续 v77d 甚至出现 consumer 占满驻留槽、producer 无法前进的死锁。

分类：逻辑控制域仍有价值，但当前物理单核 partition 不是有效融合。

---

## 12. 从历史证据得到的融合规律

### 12.1 真正有效的融合通常改变 `χ` 或暴露量

历史成功候选主要来自：

- 删除中间物化，提高 `χHBM`；
- 减少重复 query/KV 工作，提高 `χF`；
- 压缩通信 payload，提高 `χNV`；
- 将通信放入已有计算窗口，降低 `EN`；
- 删除真正处于关键路径的 Host/control edge，降低 `EH`；
- 让 Producer 直接生成 Consumer 布局，降低执行工作与 release time。

### 12.2 只减少 launch 的上限通常很低

如果 GPU 已经有长 kernel 排队，Host 提交位于 GPU 前方，则：

```text
launch count下降
≠ Host critical exposure下降
≠ GPU makespan下降
```

v77a 删除 PyTorch Event 包装但没有改变 GPU 依赖图，便属于这一情况。

### 12.3 最危险的是资源类别替换

融合可能把一个高效专用阶段替换成低效通用阶段：

- Tensor Core GEMM → scalar FMA；
- TMA/coalesced load → 分散 global load；
- scheduler-visible wait → resident polling；
- 独立大 grid → cooperative 串行 phase；
- 高性能 NCCL/NVLS → 低带宽自定义 pull。

这类候选即使 SOL 上升，也可能因为 `χ`、峰值资源类别或 overlap 下降而显著变慢。

### 12.4 逻辑融合与物理融合必须分开

逻辑融合可以保留：

- 统一 descriptor；
- symmetric slot 和 ownership；
- direct-write layout；
- GPU ready/done；
- 整层 executor；
- 跨模块联合搜索空间。

物理实现仍可选择：

```text
单 kernel
两 kernel composite
多 stream fork/join
Producer/Consumer tile pipeline
库 GEMM + 自定义 epilogue
```

当单核融合降低 `η` 或破坏前进性时，恢复多 kernel partition 不等于放弃融合思想。

---

## 13. Agent 的定量搜索策略

### 13.1 候选状态

每个候选保存：

```text
C3-TDG 子图与 critical path
ORHC 合法性与 progress 结果
机会向量 OF
风险向量 CF
TLB、实测 T、实现差距 Gimpl
SOL 向量与有用转换率 χ
NCU/Nsys/benchmark 证据及 SHA256
已使用 incubation budget
```

### 13.2 外层先搜索边界

优先级由以下结构机会决定：

1. 暴露的中间物化字节；
2. 暴露的通信 payload；
3. bulk-ready 可转换成 tile-ready 的 release advance；
4. Host critical edge；
5. Producer/Consumer 可复用的数据；
6. 可与其他资源互补重叠的窗口。

不要因为两个节点相邻就融合，也不要因为 kernel 很小就默认它值得吸收。

### 13.3 内层搜索实现差距

当 `Pstruct>0` 但首次实现变慢时，按顺序检查：

```text
执行工作是否增加：instructions、Tensor ops、bytes
register/SMEM/live range 是否扩大
occupancy 和 waves 是否下降
No Eligible、scoreboard、barrier 是否上升
是否丢失原有 stream overlap
Producer release 是否变晚
是否存在 tail、skew 或串行 phase
等待是否占据 producer 所需资源
```

内部搜索变量包括 tile、warp role、CTA 数、cluster、pipeline stage、数据布局、vectorization、prologue/epilogue placement、kernel partition 和 stream placement。

### 13.4 Incubation budget

结构上好的候选允许首次回退，但必须设置固定预算，例如：

```text
最多 3 个资源修复方向
每个方向最多 3 个 schedule 版本
至少 1 次 NCU Full
至少 1 次全局 Nsys
每个可运行版本 Req16/Req128 最少 5 轮 E2E
```

预算耗尽后，若候选的性能上置信界仍无法超过现有 Pareto front，则回退物理实现并保留逻辑边界与失败证据。

### 13.5 Agent 奖励不能使用 SOL 单值

建议使用分层奖励：

$$
R=
w_T g_T+
w_P P_{struct}+
w_U G_u-
w_R\,\mathrm{Risk}-
w_V\,\mathrm{Var}.
$$

其中：

- `g_T`：端到端或目标子图收益；
- `P_{struct}`：结构下界收益；
- `G_u`：广义有用利用率改善；
- `Risk`：精度、workspace、progress、复杂度风险；
- `Var`：测量方差与不确定性。

真实晋升仍由端到端硬门槛决定，奖励只用于排序和预算分配。

---

## 14. 标准实验记录格式

每次融合实验至少记录：

| 类别 | 必填字段 |
|---|---|
| 语义 | model、shape、dtype、请求数、每请求 new/cached、输出 hash |
| 图变化 | before/after C3-TDG、融合节点集合、物理 partition |
| Host | launch 数、CUDA API 时间、Host critical exposure |
| Compute | useful FLOPs、executed instructions、Tensor Pipe、Compute SOL |
| Memory | HBM/L2 bytes、hit rate、Memory/DRAM SOL、spill |
| Communication | payload、collective/slot transaction、NVLink/NIC 时间、隐藏率 |
| Residency | registers、SMEM、occupancy、CTA/SM、waves、progress reserve |
| 时间 | kernel、子图 envelope、capture span、TTFT、原始样本 |
| 归因 | `Pstruct`、`Pimpl`、`Rcap`、主要正负项 |
| 证据 | commit、命令、环境、NCU/Nsys 路径、SHA256 |

推荐汇总模板：

```text
Fusion ID:
Semantic subgraph:
Before partition:
After partition:
Structural opportunity:
Structural risk:
NCU SOL/HFU change:
Useful utilization/MFU change:
Nsys exposed-time change:
E2E paired result:
Classification:
Next action:
```

---

## 15. 可验证的论文假设

这套理论可以形成以下实验假设。

### H1：MFU 比单一 SOL 更能预测同语义计算融合收益

同语义子图中，将 `χF × Tensor/HFU` 作为预测量，应比单独使用 Compute SOL 或 Tensor Pipe Active 更能解释最终时延。

### H2：结构下界与实现差距能区分应继续优化还是立即回退

对于首次回退的融合，`Pstruct>0` 的候选经过有限内部搜索后获得收益的概率，应显著高于 `Pstruct≤0` 的候选。

### H3：暴露成本比总成本更能预测端到端收益

删除关键路径上的 1 MB 中间数据，应比删除完全被隐藏的更大流量更能预测 TTFT 改善。Host launch 和通信同理。

### H4：逻辑融合加可变物理 partition 优于单一 mega-kernel 假设

允许同一逻辑融合子图在单核、composite、多 stream 和 tile pipeline 之间搜索，应获得比固定单 mega-kernel 更好的 Pareto front，并降低 progress 风险。

### H5：SOL 与有用利用率的四象限具有跨模型迁移性

`SOL下降、MFU上升` 的工作消除型优化，以及 `SOL上升、MFU下降` 的虚假繁忙型回退，不应只存在于 DSV4，而应在其他 Attention、MoE 和多模态模型中重复出现。

---

## 16. 最终判定流程

```text
1. 选择同语义闭合子图 S0/S1
2. ORHC 检查正确性、所有权、容量和前进性
3. C3-TDG 计算边界变化、release time 和新 overlap 窗口
4. 估计机会向量 OF、风险向量 CF 和结构下界 TLB
5. 实现最小可运行融合版本
6. 用 NCU 测 SOL、实际工作、occupancy 和 stall
7. 用 Nsys 测 envelope、Host exposure、通信暴露和关键路径
8. 用同语义 E2E 配对测试决定是否有效
9. 分解 Pstruct 与 Pimpl
10. A/B 级候选晋升，C 级限额孵化，E/F 级回退物理实现
```

最终原则是：

> 好的融合不是“把更多代码塞进一个 kernel”，也不是“让某个 SOL 数字更高”。好的融合应降低同语义子图的结构下界，或显著缩小实现差距，并把删除的物化、通信、Host 控制或冗余计算真实转化成关键路径上的有用工作吞吐。SOL 用来解释资源是否繁忙，MFU 与广义有用利用率用来判断繁忙是否有价值，Nsys 与端到端测试负责裁决收益是否真正暴露给用户。

---

## 17. 与现有文档的关系

- 时序、rank、slot、Producer/Consumer 和融合子图表示见 [控制—计算—通信时序依赖图](D:/work/agent4kernel/reports/control-compute-communication-temporal-dependency-theory.md)。
- 语义、所有权、资源、合法重写和 Agent 搜索空间见 [所有权—资源超图演算](D:/work/agent4kernel/reports/ownership-resource-hypergraph-agent-search-theory.md)。
- DSV4 B300 端到端历史与 NCU 证据见 [DSV4 Huge 端到端优化报告](D:/work/agent4kernel/artifacts/b300_final_evidence_20260811/dsv4-huge-b300-end-to-end-optimization-report.md)。
- Attention-DP4 v76/v77 系列的物理融合正反例见 [Attention-DP4 优化进展](D:/work/agent4kernel/reports/dsv4-attention-dp4-optimization-progress-20260812.md)。
