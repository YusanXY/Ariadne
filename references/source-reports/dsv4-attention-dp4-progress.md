# DeepSeek V4 Flash Attention-DP4 优化进展（B300）

更新时间：2026-08-12（Asia/Shanghai）

## 1. 结论

当前正式最佳版本是 **Huge v76 / deferred-raw**，提交 `b9cc7e5`。在相同的 Eager、TP4、EP4、Attention-DP4 条件下：

- Req16：TTFT 中位数从 Native 的 `695.3 ms` 降到 `460.2 ms`，加速 `1.5109×`，时延下降 `33.81%`。
- Req128：TTFT 中位数从 Native 的 `4462.3 ms` 降到 `3690.2 ms`，加速 `1.2092×`，时延下降 `17.30%`。
- 相对 Native MegaMoE W4A8，Req16/Req128 分别为 `1.3018×` / `1.0805×`。
- 正式五轮 CV 为 `0.85%` / `0.48%`，在当前 B300 环境中表现稳定。

v77a 把跨 stream 的 PyTorch Event 包装改为 CUDA event/stream 原语，确实减少了 Host API 包装，但没有缩短 GPU 关键路径：Req16/Req128 分别比 v76 慢 `0.17%` / `0.48%`。后续 v77b–v77e 将 TopK6、NVLS、shared add 和 mHC post 进一步物理融合，并尝试 GPU epoch 与保留驻留空间；kernel 数继续下降，但融合体内部变慢，仍未超过 v76。因此远端最佳分支固定在 v76；v77a 及后续试验只在本地保留，直到有端到端收益才晋升。

## 2. 固定测试语义

| 项目 | 配置 |
|---|---|
| 主机 | B300-M3，4×B300 |
| 模型 | `/mnt/b300-shared/models/DeepSeek-V4-Flash` |
| 工作树 | `/mnt/b300-shared/home/gjy/sglang_huge/.runtime/moe_mhc_v37_worktree` |
| 执行模式 | Eager、Prefill、无 CUDA Graph |
| 并行 | TP4、EP4、DP4，`enable-attention-dp` |
| Req16 | 16 个请求，每请求 cached=16384、new=4096，合计 new=65536 |
| Req128 | 128 个请求，每请求 cached=16384、new=4096，合计 new=524288 |
| 输出 | 每请求 output=1 |
| 计时 | 服务端同一正式路径，排除模型加载、JIT、prefix 构建和 shape warm-up；五轮取中位数 |
| 主指标 | `last_ttft`；吞吐按 `请求数 × 4096 / TTFT` 计算 |

注意：`new=4096` 对每一个请求生效，不是整个 batch 共用 4096 token。

## 3. 完整性能表

下表中 Native、MegaMoE、v75、v76、v77a 使用五轮中位数；v71/v72/v74 是当时阶段性正式中位数。加速比均以同 workload 的 TTFT 中位数相除。

| 版本 | 核心变化 | Req16 TTFT (ms) | vs Native | vs MegaMoE | Req128 TTFT (ms) | vs Native | vs MegaMoE | 状态 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Native Attention-DP4 | SGLang 原生 DP4 baseline | 695.3 | 1.0000× | 0.8616× | 4462.3 | 1.0000× | 0.8935× | 基准 |
| Native MegaMoE W4A8 | MegaMoE dispatch/combine/A2A；实际 `Fp8MoEMethod` | 599.1 | 1.1606× | 1.0000× | 3987.1 | 1.1192× | 1.0000× | 对照；非严格单变量 A/B |
| Huge DP4 初始 | Huge 整层路径初步接入 DP4 | 642.5 | 1.0822× | 0.9325× | 4298.0 | 1.0382× | 0.9277× | 历史 |
| Huge v71 | NVLS 归约 + BF16 HADD2；GPU epoch 同步 | 473.8 | 1.4675× | 1.2645× | 3783.4 | 1.1794× | 1.0538× | 历史 |
| Huge v72 | 将 routed scale=1.5 折入 finalize | 465.1 | 1.4949× | 1.2881× | 3733.1 | 1.1953× | 1.0680× | 历史 |
| Huge v74 | packed TopK 直接消费，减少中间布局/边界 | 461.5 | 1.5066× | 1.2982× | 3718.7 | 1.2000× | 1.0722× | 历史 |
| Huge v75 | exact TopK6 稳定压缩；保持原次序累加和两次 BF16 舍入 | 470.6 | 1.4775× | 1.2731× | 3709.0 | 1.2031× | 1.0750× | 历史 |
| **Huge v76** | **deferred raw；整层 executor 接管 finalize，去除 generic helpers/copy/metadata kernels** | **460.2** | **1.5109×** | **1.3018×** | **3690.2** | **1.2092×** | **1.0805×** | **当前正式最佳** |
| Huge v77a | 原生 CUDA event/stream memory composite，减少 PyTorch Event 包装 | 461.0 | 1.5082× | 1.2996× | 3708.0 | 1.2034× | 1.0753× | 未晋升；本地保留 |
| Huge v77b | 单 cooperative kernel 物理融合 exact TopK6 + ready/done epoch + NVLS + shared add + mHC post | 465.9 | 1.4924× | 1.2859× | 3736.0 | 1.1944× | 1.0672× | 未晋升；边界扩大成功，内部待优化 |
| Huge v77c | 128 threads / 最多 1184 CTA，降低 TopK phase 每 CTA 串行 token 数 | 466.6 | 1.4901× | 1.2840× | 3745.2 | 1.1915× | 1.0646× | 未晋升；CTA 翻倍无收益 |
| Huge v77d | shared stream 用 GPU memory epoch 发布完成；592 CTA 融合核在 grid barrier 后等待 | — | — | — | — | — | — | 失败证据；全驻留 cooperative grid 阻塞 producer，首个 prefix forward 死锁 |
| Huge v77e | 融合核限制为 444 CTA（148 SM × 3），为 shared expert 保留每 SM 一个驻留槽 | 471.0 | 1.4762× | 1.2720× | 3755.4 | 1.1882× | 1.0617× | 正确运行但未晋升；相对 v76 慢 2.35% / 1.77% |

最佳版本的增量吞吐：

| 版本 | Req16 token/s | Req128 token/s |
|---|---:|---:|
| Native Attention-DP4 | 94,254 | 117,493 |
| Native MegaMoE W4A8 | 109,391 | 131,496 |
| Huge v76 | **142,408** | **142,076** |

## 4. 五轮原始样本与稳定性

| 版本 | Req16 五轮 TTFT (ms) | Median / CV | Req128 五轮 TTFT (ms) | Median / CV |
|---|---|---|---|---|
| Native DP4 | 700.9, 697.4, 695.3, 667.7, 680.6 | 695.3 / 2.02% | 4432.1, 4519.6, 4462.3, 4445.0, 4559.4 | 4462.3 / 1.20% |
| Native MegaMoE | 580.9, 606.8, 575.7, 599.1, 618.7 | 599.1 / 3.00% | 3906.9, 3987.1, 3779.2, 4028.6, 4027.3 | 3987.1 / 2.67% |
| Huge v75 | 483.5, 496.3, 470.6, 461.4, 461.1 | 470.6 | 3887.6, 3709.0, 3683.8, 3671.9, 3725.1 | 3709.0 |
| **Huge v76** | **468.8, 460.2, 459.6, 460.0, 460.4** | **460.2 / 0.85%** | **3661.3, 3690.2, 3704.5, 3668.9, 3691.3** | **3690.2 / 0.48%** |
| Huge v77a | 473.5, 461.4, 461.0, 461.0, 460.3 | 461.0 | 3677.4, 3746.0, 3674.4, 3708.0, 3712.3 | 3708.0 |
| Huge v77b | 474.3, 465.9, 465.2, 465.2, 484.4 | 465.9 / 1.79% | 3737.2, 3748.5, 3729.3, 3733.9, 3736.0 | 3736.0 / 0.19% |
| Huge v77c | 473.9, 466.7, 466.6, 466.6, 466.2 | 466.6 / 0.71% | 3755.6, 3753.4, 3735.9, 3731.4, 3745.2 | 3745.2 / 0.28% |
| Huge v77e | 482.9, 471.0, 473.0, 469.2, 469.7 | 471.0 / 1.19% | 3753.5, 3772.4, 3753.0, 3755.4, 3772.1 | 3755.4 / 0.27% |

## 5. 加速来自哪里

1. **整层入口扩大优化空间。** DSV4 专用 Worker、ModelRunner 和整层 executor 预绑定权重、workspace、stream 与 batch descriptor，避免逐层 Python 元数据重建和通用 backend 分发。
2. **Attention-DP 数据本地化。** local token/routing 与 packed route 留在 GPU；MXFP8 query/scale 直接 gather，避免 BF16 gather 后再次量化。
3. **shared expert 与 routed MoE 重叠。** shared expert 在 TP1 本地 token 上由替代 stream 执行，与 routed MoE 并行，不再对 global gathered buffer 重复计算。
4. **GEMM2 直接写对称内存。** FlashInfer GEMM2 输出进入固定双缓冲 symmetric slot，消除中间输出复制。
5. **GPU epoch 协议。** ready/done epoch 和 slot 复用控制在 GPU 上完成，删除 Host barrier 与逐层 CPU 协调。
6. **NVLS 直接归约。** 四个 TP partial 用 NVLS multimem 直接 reduce；同一尾部同时完成 BF16 shared add 与 mHC post，不产生单独 reduced-local tensor。
7. **边界融合。** HADD2 向量加法、scale 折叠、packed TopK、deferred-raw 逐步删除布局转换、generic helper、copy 和 metadata kernel。v76 的主要收益是缩短跨模块关键路径，而不是某一个 TopK kernel 本身显著变快。
8. **MegaMoE 的边界。** MegaMoE 已优化 MoE dispatch/combine/A2A，因此明显快于 Native DP4；Huge v76 进一步覆盖整层 executor、shared overlap、对称内存和 NVLS 尾部，仍能在其上取得 30.18%（Req16）和 8.05%（Req128）的吞吐优势。由于 MegaMoE 对照使用 W4A8/`Fp8MoEMethod`，该比较属于部署方案对照，不声称是仅切换一个开关的严格 A/B。

## 6. 正确性结论

- v76 相对 v75：Req16 `80/80` token 一致；Req128 `638/640`。
- v77a 相对 v76：Req16 `80/80`；Req128 `639/640`。
- v77a 严格单轮 smoke：Req16 `16/16`、Req128 `128/128`。
- v77b 相对 v76：输入 hash Req16/Req128 均为 `5/5`；Req16 `80/80` token，Req128 `639/640` token。该差异与 v77a 及 Native 自重复抖动同量级。
- v77c 相对 v76：Req16 `80/80`、Req128 `638/640`。
- v77e smoke 相对首个同输入 v76 样本：Req16 `16/16`、Req128 `128/128`；五轮输入 hash 均为 `5/5`，Req16 `80/80`，Req128 `639/640`。唯一差异出现在第 4 轮第 100 个 token（v76=`65`、v77e=`223`），仍处于已观测的 Native 自重复/候选抖动量级。
- 早期 25 轮 Native/Huge 对照中，selected-token logprob cosine 为 Req16 `0.999255`、Req128 `0.999323`；Native 自重复分别为 `0.999221`、`0.999396`。Huge 的 logprob MAE/RMSE 与 Native 自身非确定性处于同一量级，已按既定标准判定相对数值精度通过。

Token ID 是类别值，ID 的 L1/cosine 只作补充。正式判断以 token exact、一致率以及 selected-token logprob 的 MAE/RMSE/cosine 为主；现有证据不等价于完整 vocabulary logits cosine。

详细精度证据见 [dsv4-native-huge-stability-25-final.md](D:/work/agent4kernel/reports/dsv4-native-huge-stability-25-final.md) 和 [greedy_output_summary.json](D:/work/agent4kernel/reports/b300_greedy_output_25_final_20260810_03/greedy_output_summary.json)。

## 7. Nsys / NCU 证据

### v76 相对 v75

- Req128：GPU capture span 从 v75 的 `3807.195 ms` 降至 v76 的 `3754.482 ms`。
- kernel 数从 `41,244` 降至 `40,984`，删除 `260` 个 kernel/关键间隙。
- v76 Req16：`9,517` kernels，capture span `491.685 ms`。
- v76 Req128 主要组：TopK finalize `688 × 432.578 us`，GEMM2 `688 × 1205.327 us`，NVLS `688 × 3243.579 us`，sparse attention `688 × 2758.159 us`。

### v77a 为什么没有晋升

v77a 与 v76 的 Req128 kernel 数都为 `40,984`；v77a 直接执行 `cuEventRecord`/`cuStreamWaitEvent` 各 688 次，删除 PyTorch event create/destroy 包装，但 GPU capture span 反而为 `3788.004 ms`。主要组均小幅变慢：

| Kernel 组 | v76 (ms) | v77a (ms) |
|---|---:|---:|
| TopK finalize | 297.614 | 297.846 |
| GEMM2 | 829.265 | 830.435 |
| NVLS | 2231.582 | 2237.136 |
| Sparse attention | 1897.614 | 1906.524 |
| C4 TopK | 279.095 | 281.025 |
| C4 main | 374.072 | 376.056 |

结论：v77a 优化了 Host API 形式，但未改变 GPU 依赖图，也没有压缩关键路径；B300 抖动和各主 kernel 的小幅回退覆盖了 Host 收益。

### v77b：融合边界扩大成功，但融合体内部回退

- Req128 kernel 数由 v76/v77a 的 `40,984` 降到 `40,712`，减少 `272` 个 kernel。
- capture span 由 v76 的 `3754.482 ms` 增到 `3815.314 ms`，增加 `60.832 ms`（`+1.62%`）。
- v77b 融合 kernel 共 688 次，累计 `2754.567 ms`，平均 `4003.731 us`。
- 对照 v76 的 TopK finalize `297.614 ms` + NVLS `2231.582 ms` = `2529.196 ms`；融合体累计反而多 `225.371 ms`（`+8.91%`）。四 rank 并行后对应约 56 ms 的关键路径回退，与 capture span 增量一致。
- 资源：v77b grid=`592×256`，64 registers/thread，132 B static shared memory；v77a TopK6 为 `131072×128`、29 registers/thread、52 B shared，NVLS 为 `592×256`、64 registers/thread、80 B shared。

因此 v77b 不回退融合边界，而进入融合体内部优化：当前 592 个 persistent CTA 在 TopK phase 各自串行处理约 221 个 token。v77c 将尝试 `128 threads`、最多 `1184 CTAs`，保持 resident thread 总数并把每 CTA 的 TopK 串行 token 数减半；同时用 `blockDim.x` 驱动 NVLS hidden-chunk 步长，确保 128-thread 版本覆盖完整 hidden。

v77c 的端到端结果没有回收损失：相对 v77b，Req16/Req128 又慢 `0.15%` / `0.25%`。因此不再继续单独扩大 CTA 数；v77d 改为恢复关键 overlap：shared stream 用 GPU memory epoch 发布完成，主 stream 立即启动融合 kernel 并执行 TopK phase，只有在 phase-1 grid barrier 后才由 GPU leader 等待 shared-ready epoch，然后进入 NVLS/shared/mHC phase。这样保留单 physical kernel，同时移除 v77b 的 kernel-before-start event wait。

### v77d/v77e：GPU epoch 可行，但 cooperative residency 使方案回退

- v77d 使用 592×256 cooperative grid。592=`148 SM × 4 CTA/SM`，融合核占满可驻留 CTA；shared stream 的 DeepGEMM producer（148×256、约 208,684 B dynamic shared memory）没有执行槽，consumer 又在 grid barrier 后等待 producer epoch，形成 GPU 侧资源死锁。该失败发生在首个 prefix forward，证明跨 stream GPU wait 还必须满足 producer forward-progress 条件。
- v77e 把融合核限制为 444=`148 SM × 3 CTA/SM`，为 producer 保留每 SM 一个槽。SM103 编译、strict gate、Req16/Req128 smoke 和五轮端到端均通过，死锁被消除。
- v77e Req128 Nsys：`39,828` kernels，capture span `3859.505 ms`；融合核 688 次，累计 `2935.037 ms`、平均 `4266.042 us`，资源为 grid=`444×256`、64 registers/thread、132 B static shared memory。
- 相对 v77b，融合核累计时间增加 `180.470 ms`（`+6.55%`）；相对 v76，capture span 增加 `105.023 ms`（`+2.80%`）。kernel 数虽比 v76 的 `40,984` 少 `1,156`，关键路径仍更长，说明本轮瓶颈不是 launch 数本身。
- 时间线显示 representative layer 的 shared stream 两级 DeepGEMM/quant 在融合核启动前约 `2.065 ms` 已结束；主 stream 此时仍在 routed MoE。因而 GPU epoch 在该 Req128 稳态层没有暴露新的 overlap，444 CTA 只降低了融合核并行度。v77e 不晋升，后续应保留 v76 的关键路径，优先优化融合体内部 TopK token 分工，或寻找真正仍暴露在关键路径上的跨模块边界。

本地 profile：

- v76 Nsys：[v76_deferred_raw](D:/work/temp_nsys_reports/v76_deferred_raw)
- 早期 DP4 Nsys/NCU：[dsv4_huge_dp4_20260811](D:/work/temp_nsys_reports/dsv4_huge_dp4_20260811)
- MegaMoE Nsys：[megamoe_native_dp4_20260811](D:/work/temp_nsys_reports/megamoe_native_dp4_20260811)
- NCU full（all-head output-only）：`207.68 us`，DRAM `36.31%`，SM `26.52%`，achieved occupancy `11.93%`，122 registers/thread，130.66 KiB dynamic shared memory；主要瓶颈仍是 L1TEX scoreboard、global-load 合并和 occupancy。

## 8. 版本与证据索引

| 用途 | 标识/路径 |
|---|---|
| 当前正式最佳 | local branch `dsv4_huge_attention_dp4_deferred_raw_v76_20260812`，commit `b9cc7e5` |
| v77a 未晋升试验 | local branch `dsv4_huge_attention_dp4_stream_mem_composite_v77a_20260812`，commit `9c5d823` |
| v77b 在研 | local branch `dsv4_huge_attention_dp4_fused_finalize_nvls_v77b_20260812`；TopK6 + NVLS + mHC cooperative fusion |
| v77b 五轮 | `/mnt/b300-shared/home/gjy/sglang_huge/.runtime/b300_huge_dp4_5_v77b_fused_topk_nvls_20260812_01` |
| v77b Nsys | `/mnt/b300-shared/home/gjy/sglang_huge/.runtime/b300_huge_dp4_nsys/req128_v77b_fused_topk_nvls_profile_20260812_01.nsys-rep` |
| v77c 五轮 | `/mnt/b300-shared/home/gjy/sglang_huge/.runtime/b300_huge_dp4_5_v77c_fused_128t_20260812_01` |
| v77d 失败 smoke | `/mnt/b300-shared/home/gjy/sglang_huge/.runtime/b300_huge_dp4_smoke_v77d_gpu_epoch_req16_smoke_20260812_01` |
| v77e 五轮 | `/mnt/b300-shared/home/gjy/sglang_huge/.runtime/b300_huge_dp4_5_v77e_reserved_residency_20260812_01` |
| v77e Req128 Nsys | `/mnt/b300-shared/home/gjy/sglang_huge/.runtime/b300_huge_dp4_nsys/req128_v77e_reserved_residency_profile_20260812_01.nsys-rep` |
| Native 五轮 | `/mnt/b300-shared/home/gjy/sglang_huge/.runtime/b300_native_dp4_5_final_20260811_01/summary.json` |
| MegaMoE 五轮 | `/mnt/b300-shared/home/gjy/sglang_huge/.runtime/b300_native_dp4_megamoe_5_canonical_n5_20260811_01/summary.json` |
| Huge v76 五轮 | `/mnt/b300-shared/home/gjy/sglang_huge/.runtime/b300_huge_dp4_5_v76_stage1_deferred_raw_20260812_01` |
| 早期本地正式结果 | [reports](D:/work/agent4kernel/reports) |
| 复现手册 | [dsv4-native-huge-reproduction-guide.md](D:/work/agent4kernel/reports/dsv4-native-huge-reproduction-guide.md) |

GitHub 只维护一个 Attention-DP 最佳分支；本地继续保留 v66–v77 的实验分支。只有候选版本完成 strict workload gate、正确性、五轮端到端测试并超过 v76 后，才更新远端最佳分支。

2026-08-12 已完成远端清理并读回核验：

- 唯一保留的 DP4 分支：`dsv4_huge_attention_dp4_deferred_raw_v76_20260812`，远端 SHA `b9cc7e592bfc4ce2b618b0ab3f74fd4f15dcfa35`。
- 删除 12 条旧 Attention-DP 实验/`current` 分支；删除前的 13 个远端 tip 已保存在本地 `refs/archive/attention-dp-remote-before-cleanup-20260812/*`。
- 未改动 CUDA Graph 发布分支 `dsv4_huge_cudagraph_tp4_ep4_release_20260811@b2f93df`。
- 未改动 Eager TP+EP 发布分支 `dsv4_huge_eager_tp4_ep4_release_20260811@a60a1da`。

## 9. 下一轮方向

v77b–v77e 已完成一次“扩大融合边界 → GPU 本地化 → 边界验证 → 内部/驻留调优”的闭环。物理融合确实减少 kernel 数，但 v77d/v77e 证明跨 stream persistent/cooperative 融合受 forward-progress 与 CTA 并行度约束，当前正式路径仍应以 v76 为起点。下一轮验证顺序固定为：

1. 编译与非法 workload strict gate；gate 必须验证 local request 数和每个 `extend_len == 4096`，不能只检查总 rows。
2. Req16/Req128 单轮 token/logprob 正确性。
3. 五轮端到端 TTFT；局部下降时先用 Nsys 判断 cooperative launch、grid sync、stream overlap 是否有可优化空间。
4. Nsys 全局关键路径与 kernel 总数；需要时对主 kernel 运行 `sudo ncu --set full`。
5. 多轮仍无收益才回退融合候选，远端最佳始终保持 v76。
