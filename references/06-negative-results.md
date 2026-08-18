# 负优化与拒绝经验

负结果是静态经验库的一等成员。建议记录原假设、实现差分、实际执行的验证、before/after、可用的 NSys/NCU、失败机制、尝试过的修复、拒绝边界和 SHA。未采集的证据无需为了满足 Skill 而补采，但不要只写“变慢”。

## 1. 快速索引

| 候选 | Before → After | 结果 | 证据 | 拒绝原因 |
|---|---|---:|---|---|
| GLM Static + fused TopK producer | 6760.81 → 6751.41 tok/s | **-0.139%** | N5 + matched NSys | 局部 launch/sum减少，但未转化为端点 |
| GLM TopK V1 BM1/W2 | Graph micro baseline → candidate | **-49.53%** | micro + NCU/IR | instructions 13952→24800，跨 warp成本主导 |
| GLM TopK V2 BM2/W2 | Graph micro baseline → candidate | **-44.88%** | micro + NCU/IR | instructions 13952→21040，额外协作无收益 |
| GLM TopK V3 tuple reduction | Graph micro baseline → candidate | **-1.18%**；NCU约-5.9% | micro + NCU/IR | reduce少但 shuffle 163→243、cubin 71→81 KB |
| DSV4 FlashMLA+WO_A physical fusion | 316.672 → 340.704 us | **+7.59% latency** | NCU | live range/control/epilogue扩大，SOL与有用效率都降 |
| DSV4 v72 valid-warp prefetch | 1.9088 → 1.97168 ms | **+3.29% latency** | NCU + micro | instructions +6.5%，global loads +15.9% |
| DSV4 v74 producer+validity fusion | 1.9088 → ~2.02 ms | **约+5.8%** | NCU + 4-rank correctness | validity污染 TMA producer critical path |
| DSV4 scalar mHC post+prenorm | ~1.38 → 5.786/8.443 ms | **4.2–6.1×慢** | NCU/micro | 用 scalar FP32 FMA替代Tensor Core projection |
| DSV4 v77b cooperative mega-fusion | 2529.196 → 2754.567 ms | **+8.91% stage** | NSys + N5 | 592 persistent CTA让TopK phase每CTA串行约221 token |
| DSV4 v77d GPU epoch | 首个 prefix forward死锁 | 不合法 | smoke + runtime | consumer cooperative grid占满驻留槽，producer无法前进 |
| DSV4 v77e reserved residency | v77b → v77e仍不胜 v76 | 未晋级 | NSys + N5 | producer已在consumer前结束，减少CTA只降低并行度 |
| TP4 custom pull AR+mHC，大消息 | NCCL → custom | `0.833–0.896×` | micro/NCU | 小消息launch优势被大消息带宽损失覆盖 |
| 激进 expert placement | swap5 → swap6 | 1个Req128 token mismatch | exact output | 性能候选违反数值合同 |

## 2. 局部结构改善但端点不赢

### GLM fused TopK producer

融合 active-row mask 后，Graph nodes `3041 → 2966`、独立 mask `60000 → 0`、producer+mask `-30.8%`、Graph kernel sum `-0.711%`。但无 profiler N5 相对 Static-only 回退 `0.139%`，五个配对均略慢。

**接受的结论**：边界删除真实存在；它可能位于可隐藏区，或 producer/downstream 资源竞争和时序漂移覆盖收益。

**不接受的结论**：不能说 TopK 融合使 Serving 变快，也不能把历史 M4 同时更改 Graph warmup 的全部收益算给该融合。

**动作**：保留源码/证据，尝试有限内部候选；正式最佳保持 flag关闭。

## 3. 更多 warps/CTA 不自动提高小 TopK

GLM router是 M16/N256/K8，B300 上只有16行工作。当前 BM1/W1 已无 spill，72 registers/thread。V1/V2增加 warp或每CTA行数后，即便寄存器没有恶化，executed instructions与跨warp reduction/barrier成本大幅增加。

- V1 BM1/W2：instructions `13952 → 24800`，Graph micro `-49.53%`。
- V2 BM2/W2：instructions `13952 → 21040`，Graph micro `-44.88%`。
- V3 tuple reduction：TTIR reduce `25 → 9`，但 backend shuffle `163 → 243`、cubin `71 → 81 KB`，Graph micro `-1.18%`、NCU约回退 `5.9%`。

**经验**：源级 operation count不是最终机器指令。对小 M、小 K，不要用大 TopK/cluster算法类推；先看 SASS/NCU，再决定是否启动 Server。

## 4. 有结构潜力但物理 partition 失败

### FlashMLA + WO_A 前处理

物理融合删除一个 launch和显式边界，但 duration `316.672 → 340.704 us`，加权 Compute SOL `51.61% → 43.09%`、Memory SOL `29.57% → 24.92%`。多轮 v1–v5 未回收损失。

**决策**：保留“跨边界共享状态”的逻辑优化域，恢复更合适的物理 partition。边界扩大不等于所有阶段必须在同一 CUDA kernel。

### v77b TopK6 + epoch + NVLS + shared add + mHC post

kernel数减少272，但原 v76 TopK finalize+NVLS累计 `2529.196 ms`，融合体为 `2754.567 ms`，增加 `8.91%`；capture span增加 `1.62%`。Req16/Req128由 v76 `460.2/3690.2 ms` 退化到 `465.9/3736.0 ms`。

根因不是“融合边界一定错误”，而是同一592-CTA persistent partition承担高并行TopK与NVLS两类形状，每CTA在TopK phase串行约221 token。v77c将CTA加倍后仍慢 `0.15%/0.25%`，说明简单扩大grid无效。

**决策**：在多轮内部优化后仍不胜，远端最佳保持 v76；融合版本作为负证据保留。

## 5. Cache 指标改善但总工作增加

### Sparse FlashMLA v72/v74

- v72：L2 hit `+0.60 pp`，但 instructions `+6.5%`、global loads `+15.9%`，duration `1.9088 → 1.97168 ms`。
- v74：producer+validity把 instructions提高 `13.5%` 至 `645.078M`，registers 124、achieved occupancy 12.50%，duration约 `2.02 ms`。

**经验**：prefetch/fusion若重复索引、加载或污染 TMA producer critical path，cache hit上升仍可能更慢。判定要看有效bytes、指令、eligible warp和闭合子图时延，不使用单个 cache 指标。

## 6. SOL 高不代表实现正确

mHC post+prenorm scalar fusion以 scalar FP32 FMA替代原 Tensor Core projection，v1 `5.786 ms`、247 registers、occupancy 12.44%；v2 `8.443 ms`，而原序列约 `1.38 ms`。即使融合核 Compute SOL 55.42%、Memory SOL 73.69%，同语义相对 MFU约只剩原实现23.85%。

**经验**：融合改变峰值资源类别时，SOL可能显示“很忙”，但有用吞吐显著下降。先确认有用 FLOPs/bytes 与执行资源，再解释 SOL。

## 7. GPU 本地 wait 与 forward progress

v77d让592×256 cooperative consumer grid在barrier后等待 shared producer epoch。592=`148 SM × 4 CTA/SM`，consumer占满可驻留CTA；producer为148×256且约208684 B dynamic shared memory，无法获得执行槽，首个 prefix forward死锁。

v77e把consumer降为444 CTA保留驻留空间，死锁消失，但时间线显示 shared producer在consumer启动前约2.065 ms已经结束，没有新增overlap；融合kernel因CTA更少而变慢。

**经验**：GPU控制本地化需要三份合同：memory ordering、stream dependency和residency/progress。逻辑无环不代表物理调度可前进；reserved residency也只有在producer真正与consumer重叠时才有价值。

## 8. 小消息 collective 结论不能外推到大消息

TP4 custom pull AR+mHC在64 token时可达 `1.70–1.89×`，但 M65536 仅为 NCCL 的 `0.833–0.896×`。launch/Host优势在小消息主导，带宽在大消息主导。

**经验**：用户若关心多种通信载荷，可在验证模板中列出小/中/大 payload 与 rank-tail；不要把一次 micro 结果无条件外推到所有 shape。

## 9. 数值失败永远优先于性能

DSV4 workload-specific expert map中，layer42 swap5被接受；增加到swap6会产生1个Req128 token mismatch，同时平衡layer41/42会产生3个mismatch。由于该实验的用户协议要求 exact token，即使barrier可能继续下降也被拒绝。

**经验**：布局、归约次序、BF16舍入和tie-break都可能改变token。在要求 exact token 的项目里，可把这类候选标为 `invalid_correctness` 并仅保留性能诊断；若用户允许近似，则应使用其另行定义的质量指标裁决。

## 10. 无效或不可比 profiler

- 早期 DSV4 Native NSys只覆盖部分EP rank，不能用其AllReduce占比解释最终 `1.51–1.53×`。
- 历史 CUDA Graph分支早于后续Eager TP4/peer-Q/MoE改造，不能做“只差Graph开关”的因果比较。
- DSV4 Pro旧profile在正式benchmark后混入第二次prompt/prefill pass，且TVM FFI cache命中其他worktree产物；只能作为采集语义反例。

**经验**：不完整证据不是“低置信正证据”，而是 D 级诊断证据。修复采集后重跑，不能在报告中靠文字补齐缺失rank或错误window。

## 11. 何时继续，何时回退

首次性能下降时：

1. 先确认语义、路径和正确性；
2. 判断结构 saving是否为正：是否真的删除物化、通信、冗余计算或暴露同步；
3. 用 NCU定位实现 penalty，用 NSys判断是否位于关键路径；
4. 若结构 saving为正，可继续尝试隔离的物理实现；尝试数量和 profile 范围由当前证据与用户协议决定；
5. 若多轮仍不能降低闭合子图 envelope/端点，回退物理实现；
6. 若结构 saving非正、正确性失败或forward-progress不成立，立即拒绝；
7. 无论接受或拒绝，都写回搜索图和证据目录。

首次局部下降不一定否定扩大边界；长期无进展也不应无限孵化。Agent 可根据当前证据快速决定继续、搁置或回退，并记录理由。
