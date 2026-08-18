# DeepSeek V4 Pro Decode 端到端优化进展（2026-08-13）

## 当前结论

DeepSeek V4 Pro 的独立优化路线已经完成可复现 benchmark、严格 workload gate、运行时配置指纹、完整 token 输出保存、8-rank Nsys 归因和首批端到端候选。当前最高性能候选是 `MegaMoE MXF4 + fused mHC post/pre + DP local-control broadcast`：在 B300-M3、Req64、每请求 100K 输入和 1K 输出下，旧兼容吞吐字段五轮中位数为 **3076.21 tok/s**，相对 Native FP8 五轮中位数 **2958.86 tok/s** 提升 **1.0397x / 3.97%**。其中可稳健归因于 MXF4+mHC 的收益为 3.87%，local-control 的额外 0.09% 仍处于噪声范围。

该候选尚未完成修复版 harness 下的完整 token vector 精度校验和纯 steady-decode Nsys，因此暂不晋升为正式最佳版本。

## 固定 workload 与服务配置

| 项目 | 设定 |
|---|---|
| 模型 | `/var/b300-shared/models/DeepSeek-V4-Pro` |
| 硬件 | B300-M3，8 x NVIDIA B300 SXM6 AC |
| 请求 | Req64 |
| 每请求输入 / 输出 | 100,000 / 1,000 token |
| 并行 | TP8、EP8、DP8、Attention-DP |
| MoE | MegaMoE |
| 静态显存比例 | 0.835 |
| SWA full-token ratio | 0.075 |
| Decode CUDA Graph 最大 batch | 544 |
| GEMM | DeepGEMM；WQ_A/WKV 融合与 PDL 开启 |

严格 gate 要求 64 个请求均分到 8 个 DP rank，每 rank 8 个请求，且每 rank 至少容纳 808,000 KV token。每条输出必须恰好 1,000 token、无 retraction；修复版 harness 保存完整 token vector、输入和输出 SHA256。

## 当前端到端数据

以下数据来自相同 B300-M3、相同服务配置和同一套旧兼容 `one_batch_server` 计时字段。远端旧脚本存在 `--seed` 未传给数据集的问题，因此五轮是相同输入重复稳定性，不代表五组不同输入；独立分支提交 `0b1b84613` 已修复。

| 版本 | 五轮原始吞吐（tok/s） | 中位数 | 均值 | CV | 对 Native |
|---|---|---:|---:|---:|---:|
| Native FP8 | 2969.46, 2958.86, 2956.00, 2950.63, 2989.55 | 2958.86 | 2964.90 | 0.46% | 1.0000x |
| MegaMoE FP4 activation + MXF4 | 3078.03, 3029.32, 3023.82, 3082.68, 3006.59 | 3029.32 | 3044.09 | 1.00% | 1.0238x / +2.38% |
| MXF4 + fused mHC | 3073.46, 3071.42, 3060.32, 3095.76, 3075.48 | **3073.46** | **3075.29** | **0.37%** | **1.0387x / +3.87%** |
| MXF4 + fused mHC + DP local control | 3080.58, 3088.40, 3047.63, 3076.21, 3070.99 | **3076.21** | 3072.76 | 0.45% | **1.0397x / +3.97%** |
| MXF4 + mHC，shared expert 拆分到 alt stream | 3064.86, 3113.11, 3053.12, 3061.78, 3063.12 | 3063.12 | 3071.20 | 0.70% | 1.0352x / +3.52% |

MXF4 五轮逐轮均高于对应 Native 轮次。`MXF4 + fused mHC` 相对纯 MXF4 中位数继续提升 1.46%。

`--enable-dp-attention-local-control-broadcast` 避免默认的全 TP Gloo 控制广播，五轮中位数只比 MXF4+mHC 高 0.09%，处于噪声范围；它未回退且拓扑更合理，但不单独计为已证实的性能收益。

将 shared expert 从 MegaMoE 的额外 expert slot 拆出，并在 alt stream 与 routed MegaMoE 重叠，出现过 3113.11 tok/s 的更高单点，但五轮中位数比 fused-shared 低 0.34%，CV 增至 0.70%。当前额外 shared GEMM、每层 stream join/event 固定成本抵消了重叠，保留为有上限但未优化完成的大边界候选。

## 已验证的优化原因

### MegaMoE FP4 activation + MXF4

将 MegaMoE activation 和对称通信 buffer 改为 FP4，并将两级 MoE mainloop 切换到 K=64 dense MXF4 路径，降低 activation/通信中间量带宽与显存流量。其端到端五轮中位数收益为 2.38%。

### fused mHC post/pre

跨 Decoder Layer 边界合并上一层 `hc_post + residual write` 与下一层 `hc_pre + RMS/square-sum partial`。目标 decode shape 为每 rank M=8、hidden=7168、HC=4；小 batch 使用 TileLang FMA 融合 kernel，减少独立 launch 和中间 BF16/FP32 显存读写。叠加 MXF4 后端到端中位数再提升 1.46%，且 CV 从纯 MXF4 的 1.00% 降至 0.37%。

### 运行正确性修复

MegaMoE per-rank capacity 必须固定为 8320。旧默认 1024 小于 Pro 解析出的 2048-token chunked prefill，导致 prompt build 静默退出 MegaMoE 并命中不支持原始 FP4 expert scale layout 的 Triton fallback。修正后 100K prompt build、Decode Graph capture 和 64x1000 generation 均可完整运行。

### device-side scheduler sync 诊断

将 DP scheduler 的 56-byte 控制 all-gather 改走 NCCL device group，在关闭 CUDA Graph 时可以完成健康生成；启用 Decode CUDA Graph 时，全部 8 个 graph batch capture 完成后约 63 秒触发 8-rank `CUDA error: unspecified launch failure`。异步错误在下一次 fallback tensor 构造处被观测，尚不能把该处认定为原始出错 kernel。当前证据指向 scheduler NCCL control collective 与 Graph replay/stream 生命周期的组合，而不是 MXF4 或 mHC 数值路径。该候选未进入性能表，也不会以关闭 Graph 作为最终方案。

### 无收益候选

- `scheduler-recv-interval=4`：3071.05 tok/s；`=8`：3047.03 tok/s。降低无请求时 Host polling 没有扩大吞吐，说明它不是当前主瓶颈。
- MegaMoE capacity 4096：3062.54 tok/s，且 TTFT 从约 72.8 秒退化到 77.5 秒。DeepGEMM 源码确认 capacity 是 SM100 kernel 模板常量：8320 进入 prefill full-pool geometry，小于 6144 进入 decode ring/wave geometry。单 handle 改小不成立；后续应保留 8320 prefill handle，另建 256/512/1024 decode handle做隔离。
- MegaMoE capacity 6144：单轮 3064.78 tok/s、TTFT 77.35 秒，相对当前最佳吞吐下降 0.37%，TTFT 退化约 4.1 秒。6144 仍属于覆盖完整 token pool 的非回绕路径，说明即使只收缩 full-pool 模板，单 handle 也没有端到端收益。

DeepGEMM 的 token capacity 以 384 对齐。已通过其公开 buffer-size API 固定双 handle 的显存预算：请求 decode capacity 256/512/1024 分别对齐到 384/768/1152，单卡 symmetric buffer 约 0.615/0.966/1.317 GiB；Prefill 8320 对齐到 8448，约 7.853 GiB。当前 server Graph capture 前尚有约 42 GiB 余量，因此首选 decode=256 的额外 0.615 GiB/卡具备实测条件。

## 已完成代码与路径

本地独立分支：`develop_dsv4pro_decode_throughput_yusan`，已提交基线代码截至 `0b1b84613`，基线 `4584ea7aed6820226a94a2e56844a8c015d63260`。当前工作树另已实现 Prefill/Decode 双 MegaMoE handle，等待 Linux/B300 动态验证后提交。

| 类别 | 文件 | 内容 |
|---|---|---|
| 严格 E2E | `python/sglang/benchmark/one_batch_server.py` | 服务端时间戳、完整 token vector、DP rank、decode/steady throughput、first-token profiler barrier、seed 修复 |
| 服务指纹 | `python/sglang/srt/entrypoints/http_server.py` | 模型、MegaMoE variant、优化 variant、WQ_A/WKV、PDL 等真实状态 |
| DP 路由 | `python/sglang/srt/managers/tokenizer_manager.py` | scheduler DP rank 回传 benchmark |
| DP sync 候选 | `python/sglang/srt/managers/scheduler_components/dp_attn.py` | device process group、复用 GPU workspace、合并为一次 D2H、跳过静态场景 inactive fallback |
| mHC 融合 | `python/sglang/kernels/ops/layernorm/mhc.py` | 跨层 post/pre/norm 小 M 融合和 tile/split 参数化 |
| 双 MegaMoE handle | `python/sglang/srt/layers/moe/mega_moe.py`、`python/sglang/srt/environ.py` | 按 `ForwardMode` 选择 Prefill 8320 与 Decode 专用容量；容量非法或 token 超限直接报错，不按 token 数猜阶段 |
| 测试入口 | `scripts/dsv4_pro_decode/` | N=5、MegaMoE/优化矩阵、Nsys、输出比较、汇总 |
| Nsys 分析 | `scripts/dsv4_pro_decode/analyze_decode_nsys.py` | 8 GPU、Graph node、外部 kernel/API/OS wait、busy/idle/family 归因 |
| 精确 shape 微测 | `benchmark/kernels/deepseek/benchmark_dsv4pro_{mhc_fused_post_pre,wqa_wkv_fusion}.py` | DP8 decode 的 M=8/H=7168/HC=4 和 WQ_A/WKV shape |

## Profile 证据状态

已有一份 baseline Nsys 揭示旧 `one_batch_server` 会在正常 benchmark 后再运行一次 profile pass；第二次 pass 混入 prompt/prefill，且当时 TVM FFI cache 未隔离，命中了其他 worktree 的 C128 产物。因此该报告仅作为“profile 语义和 cache 必须修复”的诊断证据，不能把其中 MegaMoE 46% 当成 steady-decode 热点占比。

独立分支已经加入 first-token barrier 和独立 `TVM_FFI_CACHE_DIR`。正式 Nsys 必须只覆盖所有请求完成首 token 后的 `64 * 999 = 63,936` 个 decode token，并验证 8 个 rank/GPU timeline 完整。

## 下一步

1. 对最佳候选运行不同真实 seed，并保存完整 token vector；与 Native 自重复噪声对照。
2. 捕获 Native 和最佳候选的纯 steady-decode Nsys，再对关键 kernel 做 full-set NCU。
3. 在 B300 Linux 临时 worktree 验证已实现的 MegaMoE prefill/decode 双 symmetric-buffer handle；prefill 保持 8320 full-pool，优先从 decode=256 开始，再扫描 512/1024 ring geometry。
4. 设计 Req64/DP8 静态 scheduler 控制快路，消除每 token all-gather，同时保持 Decode CUDA Graph。
5. 用 Graph 内 timeline 优化 split-shared 的 join/event，使其 3113 tok/s 上限转化为稳定收益。
6. 按“扩大 GPU 融合/本地化边界 → 优化边界 → 优化融合体内部 → 重新端到端验证”循环迭代。
