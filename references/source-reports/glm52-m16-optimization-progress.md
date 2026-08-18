# GLM-5.2 Req128 / local-M16 Decode 优化进展

更新时间：2026-08-18（Asia/Shanghai）

## 固定实验合同

- 8×B300/SM103，TP8/DP8/EP8，attention-DP。
- 单机独立 PD Decode 计算节点；P→D 传输使用 deterministic fake backend，模型 Decode、KV、DSA、MoE、DeepEP、collective 与 CUDA Graph 均真实执行。
- DeepEP low-latency，FP8 E4M3 KV，page size 64，context 307200。
- `max-running-requests=128`，每 rank local-M16。
- CUDA Graph max-bs 16，捕获桶 `[1,2,4,8,12,16]`。
- 128 个请求，每请求 100K input、1K output；正式 decode numerator 为 127872 token。
- temperature 0、固定 seed、显式 DP routing `[16]×8`。
- overlap schedule 关闭；无 queue、retraction 或 Graph fallback。

## 版本计数

当前 local-M16 主线完成 5 次优化迭代，共 6 个可区分版本（含 Native）：

1. Native baseline。
2. Exact-M16 static balanced-DP。
3. Static-DP + fused TopK producer。
4. TopK V1：M16 BM1/W2。
5. TopK V2：M16 BM2/W2。
6. TopK V3：M16 tuple reduction。

前三个版本完成正式端到端 N5；后三个版本在 GPU microbenchmark/NCU 阶段被淘汰，未启动端到端 Server。旧 local-M4 的 18 阶段使用不同 workload，不与本表混排。

## 正式端到端结果

| 排名 | 版本 | N5 原始吞吐（tok/s） | 中位数 | 相对 Native | 相邻版本 | 状态 |
|---:|---|---|---:|---:|---:|---|
| 1 | Exact-M16 static balanced-DP | 6753.53 / 6763.16 / 6760.81 / 6762.24 / 6755.44 | **6760.81** | **+2.818%** | +2.818% | 当前最佳 |
| 2 | Static-DP + fused TopK producer | 6744.96 / 6752.53 / 6742.14 / 6756.13 / 6751.41 | 6751.41 | +2.675% | **−0.139%** | 不晋级，保留结构证据 |
| 3 | Native | 6581.91 / 6573.30 / 6575.51 / 6586.23 / 6574.37 | 6575.51 | 基准 | — | 正式 baseline |

三组均通过：128 个请求完整、每请求 1000 token、127872 decode numerator、DP routing `[16]×8`、每 rank M16、Graph=True、queue=0、retraction=0。

Native↔Static、Native↔TopK、Static↔TopK 的正式 25-pair 比较均为 3200/3200 requests、3,200,000/3,200,000 token positions exact。该结论是固定 greedy workload 的 token-vector 等价，不扩展为任意采样设置下的 logits/概率分布等价。

## 加速原因

### 1. Exact-M16 static balanced-DP：+2.818%

固定 Req128/DP8/local-M16 后，静态物化 scheduler/DP metadata，删除每个 decode step 的 Host/GPU 控制往返。

Matched NSys（每 GPU 100 个完整 replay）：

- metadata NCCL AllGather：808 → 0。
- D2H copy：6456 → 800；仅保留 sampled token observation。
- `cudaMemcpyAsync`：15296 → 8016。
- `cudaStreamSynchronize`：8072 → 800。
- `cudaEventQuery`：2424 → 0。
- 模型 Graph 均为 3041 nodes/replay。
- Graph 内 kernel sum 20.560869 → 20.618786 ms，反而 +0.282%。

因此端点收益来自 Host/control gap 和同步删除，而不是模型 Graph kernel 变快。

### 2. Fused TopK producer：结构有效，端点未晋级

将 active-row mask 融入 router TopK producer：

- Graph nodes：3041 → 2966（−75）。
- 独立 mask launches：60000 → 0。
- producer+mask：0.363046 → 0.251312 ms/rank/step（−30.8%）。
- Graph summed kernel：−0.711%。
- active-union：−0.360%。

无 profiler N5 相对 static-only 回退 0.139%。节省位于可隐藏区、下游资源竞争或跨时段漂移均可能吸收该收益；按端点门槛不晋级，但保留融合边界和 profile 证据。

## TopK 内部负实验

| 版本 | Graph micro | NCU/IR 解释 | 结论 |
|---|---:|---|---|
| V3 tuple reduction | −1.18% | TTIR reduce 25→9，但 backend shuffle 163→243、cubin 71→81 KB；NCU Graph 约回退 5.9% | 淘汰 |
| V2 BM2/W2 | −44.88% | executed instructions 13952→21040；无 spill，额外 warp/协作成本主导 | 淘汰 |
| V1 BM1/W2 | −49.53% | executed instructions 13952→24800；寄存器下降但没有抵消额外指令 | 淘汰 |

三者均通过 eager/Graph、bucket `[1,2,4,8,12,16]`、active-row 变化和负向 gate 正确性；均未启动 Server，且已精确恢复至 fused-TopK base 源码。正式最佳保持 TopK flag 关闭。

## Serving 配置收益（不计作 Huge 代码收益）

- 同 Req128/local-M16 下 Graph16 相对 eager：658.18 → 6570.49 tok/s，约 9.983×。
- M16 单波相对 M8 两波：3469.11 → 6570.49 tok/s，约 1.894×。

当前 Native 已包含 max-bs16、CUDA Graph 和 DeepEP low-latency，因此 Huge 代码相对正式 Native 的当前净收益为 2.818%。

## 残余瓶颈与下一轮

### Static 后控制面

Static-only matched NSys 中，每 rank/step 仍有 17 个 Graph 外 kernel、6 D2D + 3 H2D + 1 D2H、1 memset、1 sync 和逐步 Event 生命周期。

- inter-Graph gap median：2.89537 ms。
- 全部 gap GPU activity union：0.10159 ms。
- GPU idle/Host wait：2.79303 ms。
- sampled-token D2H API 的 17.472 ms 中，17.439 ms 与模型 Graph 重叠；post-Graph tail 仅 35.76 us，copy engine 仅 3.01 us。
- D2H return→next GraphLaunch：1.55179 ms，其中未被 CUDA/OSRT 覆盖的 Host execution 约 1.25973 ms。

下一条激进 GPU-local 路线分两阶段：

1. exact-M16 fused device descriptor producer + full-step Graph，先把 17 个 descriptor/control kernel 融成一个并删除 staging copy/Event lifecycle。
2. device token carry，把 greedy sampled token、alive mask、长度/EOS 和下一步输入留在 GPU，Host observation 移出下一步 critical path。

更远期才考虑固定 K=2–8 的 device-resident Graph loop。

### Attention/dataflow

首选短周期候选为 M16 Q/K–RoPE–cache packed-Q producer，不同时启用 split-Q 或 early-K。当前相关原始边界约 0.778 ms/rank/step；结合 M4 经验，现实端点空间估计约 +0.8%～1.8%。

### DeepEP

当前 DeepEP active time 约 3.9–4.0 ms/rank/step，约 74% 没有被其他 kernel 隐藏。dispatch 几乎都与 GEMM 部分重叠，combine 与 GEMM/attention 无重叠。计划在 static-only 轨按 D96/grid86 → D64/grid64 → D48/grid43 顺序测试，combine 先固定 C0，之后再独立扫描 C96/C64/C48。

DeepEP exact commit、完整 Git bundle、build wrapper、cap `{32,64}` fail-closed 合同与 A-B-A harness 均已准备；D0/D64/D96/D48 overlay 尚未构建或测试，因此不计入性能版本。

## 证据位置

- Native NSys：`D:\work\temp_nsys_reports\glm52_native_req128_m16_graph16_deepep_ll_20260817\baseline_nsys`
- Static-only NSys：`D:\work\temp_nsys_reports\glm52_native_req128_m16_graph16_deepep_ll_20260817\static_only_nsys`
- TopK-on-static NSys：`D:\work\temp_nsys_reports\glm52_native_req128_m16_graph16_deepep_ll_20260817\topk_on_static_nsys`
- DeepEP profile：`D:\work\agent4kernel\.tmp\glm52_m16_deepep_profile_analysis`
- Static residual-control：`D:\work\agent4kernel\.tmp\glm52_m16_static_residual_control_20260818`

