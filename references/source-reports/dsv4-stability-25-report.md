# DSV4 Native vs Huge：25 次稳定性与相对精度验收报告

最后更新：2026-08-11

## 结论

在 B300-M3 的 GPU 0–3、Eager、TP4/EP4 下，Huge 对两个正式 Prefill 负载均表现出稳定加速：

| Case | Native TTFT 中位数 | Huge TTFT 中位数 | 中位数加速比 | Huge 胜出 | Native/Huge CV |
|---|---:|---:|---:|---:|---:|
| Req16，每请求 16384 cached + 4096 new | 1027.9 ms | 679.4 ms | 1.513× | 25/25 | 0.221% / 0.379% |
| Req128，每请求 16384 cached + 4096 new | 8302.5 ms | 5454.8 ms | 1.522× | 25/25 | 0.239% / 1.672% |

Req16 的 bootstrap 95% 加速比区间为 1.512–1.515×，Req128 为 1.519–1.525×。A13/B12 反序窗口的中位数加速比分别为 1.514/1.513× 和 1.519/1.527×，没有观察到足以推翻加速结论的顺序或时间漂移。

最终判定如下：

- **性能稳定性：通过。** Req16/Req128 的 Huge 均在 25/25 配对中快于 Native，中位数加速比分别为 1.513× 和 1.522×。
- **相对 Baseline 数值精度：通过。** Huge 的 selected-token logprob MAE/RMSE 与 Native 自重复噪声底限处于同一量级，cosine 均超过 0.999，未观察到显著额外精度退化。
- **严格 token-exact：不作为本轮验收口径。** Native Baseline 对相同输入连续运行也有约 9%–10% 的 top-1 翻转，因此不能用全 token 一致要求单独否决 Huge。
- **尚未覆盖：**完整词表 logits、bitwise determinism 和多 token 自回归误差累积。

## 测试固定项

- Commit：`a60a1da30f7d8ae26fa2a6936424d4031a489214`
- 模型：`/mnt/b300-shared/models/DeepSeek-V4-Flash`
- GPU：4× NVIDIA B300 SXM6 AC，GPU 0–3
- 模式：Eager，TP4、EP4，`attention-backend=dsv4`，`moe-runner-backend=flashinfer_mxfp4`
- Huge Req16：v70h identity
- Huge Req128：v70j layer42 swap5 static expert map
- 每请求：input 20480、cached 16384、new 4096、output 1
- Req16：单 wave，M=65536
- Req128：4 个 Req32 wave，每个 M=131072
- 性能样本：每个 case 的 Native/Huge 各 25 次，共 100 条
- 正确性样本：每个 case 的 Native/Huge 各 25 次，共 100 条

性能测试采用 A13 + B12 两个窗口，并在第二窗口反转 Native/Huge 顺序。服务启动、权重加载和 JIT 不计入 `last_ttft`。

## 性能分布

| Case | Backend | N | Mean | P5–P95 | Std | 增量吞吐（按中位数） |
|---|---:|---:|---:|---:|---:|---:|
| Req16 | Native | 25 | 1028.432 ms | 1025.720–1030.620 ms | 2.273 ms | 63,757 tok/s |
| Req16 | Huge | 25 | 679.792 ms | 675.780–683.440 ms | 2.579 ms | 96,462 tok/s |
| Req128 | Native | 25 | 8306.208 ms | 8282.320–8339.240 ms | 19.869 ms | 63,148 tok/s |
| Req128 | Huge | 25 | 5475.088 ms | 5435.820–5497.820 ms | 91.558 ms | 96,115 tok/s |

Req128 Huge 的标准差受少量慢样本影响，CV 为 1.672%，但 25 个 ordinal 配对仍全部快于 Native，paired speedup 的 P5–P95 为 1.510–1.532×。

## Native attention-DP4 补充基线（5 次）

2026-08-11 在同一 B300-M3 GPU 0–3、相同模型、Eager、TP4/EP4 和相同每请求 `16384 cached + 4096 new` 语义下，补充运行 Native `--dp-size 4 --enable-dp-attention`。该模式将 attention 设为 DP4/attention-TP1，FFN 仍为 TP4；不是新增 16 张 GPU，也没有启用 CUDA Graph。

| Case | Native 无 attention-DP（N=25） | Native attention-DP4 原始 5 次 TTFT | DP4 中位数 | DP4 vs 无 DP | Huge（N=25） | DP4 与 Huge |
|---|---:|---|---:|---:|---:|---:|
| Req16 | 1027.9 ms | 700.9, 697.4, 695.3, 667.7, 680.6 ms | **695.3 ms** | **1.478×** | 679.4 ms | Huge 快 1.023×（TTFT 低 2.29%） |
| Req128 | 8302.5 ms | 4432.1, 4519.6, 4462.3, 4445.0, 4559.4 ms | **4462.3 ms** | **1.861×** | 5454.8 ms | **DP4 快 1.222×**（TTFT 低 18.19%） |

DP4 的增量吞吐按中位数为 Req16 `94,256 token/s`、Req128 `117,493 token/s`；五次 CV 分别为 2.021% 和 1.203%。Req16 上 Huge 与 DP4 已接近，Huge 仍略快；Req128 上 DP4 明显快于当前 Huge。因此，原有 `1.513×/1.522×` 结论仍准确描述 Huge 相对 **Native 无 attention-DP** 的收益，但 Huge 不是 Req128 上所有 SGLang 并行配置中的最快版本。

日志确认 DP4 下每个 rank 的 `max_running_requests` 分别为 4/32，`chunked_prefill_size` 分别解析为 16384/32768。收益主要来自 attention batch 和 KV/cache 工作按四个 DP rank 分片；同时引入的控制与重组通信在 Req16 占比更大，所以 Req16 只追平 Huge，而 Req128 能获得更大的净收益。该原因是基于运行配置和日志的推断，若要做 kernel/通信的定量归因，仍需为 DP4 单独采集完整四 rank Nsys。

此补充为 5 次顺序样本，不是与 25 次 Native/Huge 同窗口交替采样；Req128 差距足够大，可作方向性结论，最终稳定性定标仍建议补充 25 次反序 A/B。

## 输出向量累计误差与余弦相似度

正确性测试使用 `temperature=0`。每个样本使用独立的 `seed=42+i`，结果中记录完整输入 ID 批次的 SHA256；两个 case 均为 25/25 Native/Huge hash 匹配，且各有 25 个不同输入批次。

Req128 为避免 radix cache 将不同请求的随机 suffix 合并，固定让 128 个请求的首个 uncached token 互不相同。该约束不改变每请求 cached/new 数量，并使 Huge 保持 4×M=131072 的严格支持形状。

### Token ID 向量

| Case | 元素数 | 完全一致向量 | 元素一致率 | 累计绝对误差 | MAE | RMSE | 全局 cosine | 单样本最小 cosine |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Req16 | 400 | 5/25 | 90.000% | 162264 | 405.660 | 4743.615 | 0.983776602 | 0.728887899 |
| Req128 | 3200 | 0/25 | 88.875% | 630764 | 197.114 | 1851.740 | 0.997114789 | 0.949868700 |

Token ID 是类别标签，ID 数值间没有连续语义。因此这里的累计绝对误差、RMSE 和 cosine 只作为用户要求的数值向量指标；正确性应以完全一致率和 token 元素一致率为主。

### 所选 token logprob 向量

| Case | 元素数 | 累计绝对误差 | MAE | RMSE | 最大绝对误差 | 全局 cosine | 单样本最小 cosine |
|---|---:|---:|---:|---:|---:|---:|---:|
| Req16 | 400 | 51.627383 | 0.129068 | 0.207962 | 1.269970 | 0.999255020 | 0.997926428 |
| Req128 | 3200 | 386.030920 | 0.120635 | 0.197678 | 1.992708 | 0.999322923 | 0.998640316 |

logprob 向量连续指标显示 Native/Huge 的输出置信度整体非常接近，但仍有足够多的 top-1 边界发生翻转，造成约 10%–11% 的 token 不一致。后续若恢复优化，应优先定位会改变 top-1 排序的层或融合边界，而不能只依赖 cosine ≥ 0.999 判定正确。

## Baseline 自重复对照

补充使用同一 Native Baseline 服务连续执行两轮 greedy 推理，每轮 5 组；第二轮逐组复用第一轮相同输入，Req16/Req128 输入 SHA256 均为 5/5 匹配。

| Case | 完全一致向量 | Token 元素一致率 | Token 累计绝对误差 | Token cosine | Logprob 累计绝对误差 | Logprob MAE | Logprob RMSE | Logprob cosine |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Req16 | 1/5 | 90.000% | 183094 | 0.844091338 | 10.262389 | 0.128280 | 0.214392 | 0.999220988 |
| Req128 | 0/5 | 90.625% | 265083 | 0.986769013 | 75.036537 | 0.117245 | 0.189388 | 0.999396141 |

因此，Native/Huge 之间约 10%–11% 的 token 不一致与 Baseline 自身约 9%–10% 的 top-1 非确定性处于同一量级。现有证据不能把这些 token 翻转全部归因于 Huge；更合理的解释是 FP8、MoE/通信归约及低 margin top-1 共同造成的数值非确定性。Token ID 数值误差和 cosine 仍只作补充，logprob 向量更适合衡量连续误差。

## 相对精度验收

本轮采用“相对 Native 可复现性噪声底限”的验收口径：

- selected-token logprob cosine ≥ 0.999；
- Huge 的 logprob MAE/RMSE 不超过 Native 自重复的 1.1 倍；
- token 不一致率相对 Native 自重复增加不超过 2 个百分点；
- 输入 SHA256 必须逐样本一致。

由于 Native 自重复为 5 组而 Native/Huge 为 25 组，累计误差不能直接横向比较；验收使用按元素归一化的 MAE、RMSE 和 cosine。

| Case | 指标 | Native→Native | Native→Huge | 相对变化 | 判定 |
|---|---|---:|---:|---:|---:|
| Req16 | Token 不一致率 | 10.000% | 10.000% | 0.00 pp | 通过 |
| Req16 | Logprob MAE | 0.128280 | 0.129068 | 1.006× | 通过 |
| Req16 | Logprob RMSE | 0.214392 | 0.207962 | 0.970× | 通过 |
| Req16 | Logprob cosine | 0.999221 | 0.999255 | +0.000034 | 通过 |
| Req128 | Token 不一致率 | 9.375% | 11.125% | +1.75 pp | 通过 |
| Req128 | Logprob MAE | 0.117245 | 0.120635 | 1.029× | 通过 |
| Req128 | Logprob RMSE | 0.189388 | 0.197678 | 1.044× | 通过 |
| Req128 | Logprob cosine | 0.999396 | 0.999323 | -0.000073 | 通过 |

据此，Huge 的两个正式负载均判定为**相对数值精度通过**。这里比较的是每次运行各自选中 token 的 logprob，不等同于完整词表 logits cosine；最终生产质量验收仍建议补充完整 logits/top-k margin 或多 token 任务评测。

## 方法学修正记录

性能驱动中 benchmark 客户端的请求参数实际为 `temperature=0`；服务端启动时打印的默认采样配置不等于该请求参数。但原性能目录没有记录输入批次 SHA256，不能证明独立 Native/Huge 服务会话之间的 ordinal 输入完全相同，因此其 token 表仍不作为正确性依据。最终正确性实验在每个 case 生成输入前显式重置独立 seed，并用 SHA256 强制验证 Native/Huge 输入配对。

第一次 greedy 测试虽然使用相同 `--seed`，但服务启动会改变客户端全局 RNG 状态，导致 Native/Huge ordinal 输入不完全一致。最终版本在每个 case 生成输入前显式重置独立 seed，并用 SHA256 强制验证输入配对。

Req128 的某个随机批次还暴露了 strict Huge 对非 exact M 的预期报错：radix suffix 合并使 M=127232，Huge 没有 fallback。最终测试通过唯一首 suffix 消除该合并，得到严格 4×M=131072。

## 证据路径

- 性能原始数据与统计：[b300_stability_25_final_20260810_01](D:/work/agent4kernel/reports/b300_stability_25_final_20260810_01)
- 确定性输出原始数据与统计：[b300_greedy_output_25_final_20260810_03](D:/work/agent4kernel/reports/b300_greedy_output_25_final_20260810_03)
- 性能摘要：[summary.md](D:/work/agent4kernel/reports/b300_stability_25_final_20260810_01/summary.md)
- 正确性摘要：[greedy_output_summary.md](D:/work/agent4kernel/reports/b300_greedy_output_25_final_20260810_03/greedy_output_summary.md)
- 逐样本性能配对：[samples.csv](D:/work/agent4kernel/reports/b300_stability_25_final_20260810_01/samples.csv)
- Baseline 自重复对照：[baseline_repeat_summary.md](D:/work/agent4kernel/reports/b300_baseline_repeat5_final_20260811_01/baseline_repeat_summary.md)
- Native attention-DP4 五次原始数据与汇总：[b300_native_dp4_5_final_20260811_01](D:/work/agent4kernel/reports/b300_native_dp4_5_final_20260811_01)

远端完整目录：

- `/mnt/b300-shared/home/gjy/sglang_huge/.runtime/b300_stability_25_final_20260810_01`
- `/mnt/b300-shared/home/gjy/sglang_huge/.runtime/b300_greedy_output_25_final_20260810_03`
- `/mnt/b300-shared/home/gjy/sglang_huge/.runtime/b300_baseline_repeat5_final_20260811_01`
- `/mnt/b300-shared/home/gjy/sglang_huge/.runtime/b300_native_dp4_5_final_20260811_01`
