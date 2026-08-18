# GLM-5.2 Native M16 formal NSys analysis

## Scope and selection

This report analyzes the formal Native standalone fake-PD Decode trace for Req128, DP8 local M16, default CUDA Graph buckets `[1,2,4,8,12,16]`, DeepEP `low_latency`, and 100 profiled decode replays.

For each (deviceId, graphNodeId), order by GPU start/end and keep the first 100 occurrences; occurrence k is replay k. The strict enclosing horizon is first selected graph-node start through last selected graph-node end on that device.

SQLite SHA-256: `97c4b9235e4cbc9067a78e793fbcbc398d308291ff4bbc074cbfae8f4af04a9b`; audit match: `True`.
Manifest audit match: `True`; stock stats audit match: `True`.

The reconstruction finds exactly 100 complete replays/device and 3041 Graph nodes/replay. Device 0 has 131 post-stop partial nodes; device 4 has one extra host launch API with no captured Graph node. Both boundary artifacts are excluded.

The stock `stats.csv` summarizes the raw capture and therefore includes the device-0 partial. It is retained as a hash-verified cross-check, but every exact counter below is recomputed from SQLite.

Manifest contract: commit `1cec0b2df79ddde81160be5d78a4ac6936f2257d`, model `/var/b300-shared/models/GLM-5.2-FP8`, semantics `req128,input_per_request=100000,output_per_request=1000,decode_tokens=127872`, max-running `128`, Graph max-bs `16`, DeepEP `low_latency` with capacity `32`, fake standalone-D `1`, overlap disabled `1`.

## Per-device exact window

| GPU | Raw Graph APIs | Extra partial nodes | Graph kernels | Interstitial eager kernels | Total kernels | Graph sum ms/step | Total sum ms/step | Graph active-union ms/step | Total active-union ms/step |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 101 | 131 | 304100 | 3069 | 307169 | 20.6375 | 20.8297 | 17.5864 | 17.7786 |
| 1 | 100 | 0 | 304100 | 3069 | 307169 | 20.6041 | 20.7913 | 17.6032 | 17.7904 |
| 2 | 100 | 0 | 304100 | 3069 | 307169 | 20.4336 | 20.5714 | 17.4162 | 17.5540 |
| 3 | 100 | 0 | 304100 | 3069 | 307169 | 20.5206 | 20.6548 | 17.5277 | 17.6619 |
| 4 | 101 | 0 | 304100 | 3069 | 307169 | 20.5407 | 20.7053 | 17.5470 | 17.7115 |
| 5 | 100 | 0 | 304100 | 3069 | 307169 | 20.5765 | 20.7221 | 17.5168 | 17.6623 |
| 6 | 100 | 0 | 304100 | 3069 | 307169 | 20.5740 | 20.7118 | 17.5185 | 17.6563 |
| 7 | 100 | 0 | 304100 | 3069 | 307169 | 20.5999 | 20.7397 | 17.5706 | 17.7104 |

Across 8 GPUs, the exact Graph body contains 2,432,800 kernel launches; the strict enclosing horizons contain another 24,552 eager launches, for 2,457,352 launches total.

- Graph body: `3041.00` launches/rank/replay.
- Finite 100-replay enclosing horizon: `3071.69` launches/rank/replay because it contains 99 control gaps.
- Steady-state cycle: `3072` launches/rank/step = 3041 Graph nodes + 31 eager control kernels.
- Mean summed kernel time: Graph `20.5609` ms/rank/step; enclosing horizon `20.7158` ms/rank/step.
- Mean kernel active-union proxy: Graph `17.5358` ms/rank/step; enclosing horizon `17.6907` ms/rank/step.
- Including memcpy engines, enclosing-horizon GPU-activity union is `17.7275` ms/rank/step.

## Top Graph kernels

`ms/rank/step` is summed duration divided by 8 ranks and 100 replays; it is not critical-path latency.

| Rank | Kernel | Calls/rank/step | Sum ms/rank/step | % Graph summed time | Category |
|---:|---|---:|---:|---:|---|
| 1 | `sm100_fp8_fp4_gemm_1d1d_impl [0fa57377]` | 330.000 | 4.6145 | 22.44 | Tensor-core / routing GEMM |
| 2 | `combine [aa2b32ab]` | 150.000 | 2.4003 | 11.67 | DeepEP low-latency communication |
| 3 | `dispatch [d9ec50cd]` | 150.000 | 1.5439 | 7.51 | DeepEP low-latency communication |
| 4 | `flash_fwd_splitkv_mla_fp8_sparse_kernel [d56c67e6]` | 78.000 | 1.4485 | 7.05 | DSA / FlashMLA attention |
| 5 | `sm100_fp8_fp4_gemm_1d1d_impl [7db4ef15]` | 75.000 | 0.9384 | 4.56 | Tensor-core / routing GEMM |
| 6 | `flash_fwd_mla_combine_kernel [ad00b39f]` | 78.000 | 0.9298 | 4.52 | DSA / FlashMLA attention |
| 7 | `sm100_fp8_fp4_gemm_1d1d_impl [f1d554bf]` | 78.000 | 0.8642 | 4.20 | Tensor-core / routing GEMM |
| 8 | `per_token_group_quant_8bit_v2_kernel [1c93cf9c]` | 411.000 | 0.8517 | 4.14 | Norm / quant / elementwise |
| 9 | `sm100_paged_mqa_logits [3b61dc0b]` | 21.000 | 0.8002 | 3.89 | DSA / FlashMLA attention |
| 10 | `sm100_fp8_fp4_gemm_1d1d_impl [28e5646b]` | 75.000 | 0.6696 | 3.26 | Tensor-core / routing GEMM |
| 11 | `kernel_cutlass_kernel_flashinfernormkernelsfused_add_rmsnormFusedAddRMSNormKernel_object_at__tensorptrbf16gmemalign128o614461441_tensorptrbf16gmemalign128o614461441_tensorptrbf16gmemalign_0 [65cf4086]` | 156.000 | 0.6322 | 3.07 | Norm / quant / elementwise |
| 12 | `topk_small_batch_kernel [333a6fdc]` | 21.000 | 0.5867 | 2.85 | DSA / FlashMLA attention |
| 13 | `nvjet_sm103_tst_128x16_64x12_2x1_2cta_v_bz_TNT [a04e73dd]` | 78.000 | 0.4117 | 2.00 | Tensor-core / routing GEMM |
| 14 | `nvjet_sm103_tst_256x16_64x6_2x1_2cta_v_bz_TNT [a2be3f56]` | 78.000 | 0.3806 | 1.85 | Tensor-core / routing GEMM |
| 15 | `fused_rope_kernel [2d8f6d51]` | 78.000 | 0.3725 | 1.81 | DSA / FlashMLA attention |
| 16 | `nvjet_sm103_tss_32x64_64x16_4x1_v_bz_splitK_TNN [891462a1]` | 75.000 | 0.3092 | 1.50 | Tensor-core / routing GEMM |
| 17 | `nvjet_sm103_tst_384x16_64x4_2x1_2cta_v_bz_TNT [c1d9206f]` | 1.000 | 0.3006 | 1.46 | Tensor-core / routing GEMM |
| 18 | `_router_triton_kernel [dbc32c21]` | 75.000 | 0.2503 | 1.22 | Tensor-core / routing GEMM |
| 19 | `silu_mul_quant_varlen_kernel [81978166]` | 75.000 | 0.2075 | 1.01 | Norm / quant / elementwise |
| 20 | `splitKreduce_kernel [dfe7b3ee]` | 75.000 | 0.2036 | 0.99 | Tensor-core / routing GEMM |

## Graph work categories

| Category | Calls/rank/step | Sum ms/rank/step | % Graph summed time |
|---|---:|---:|---:|
| Tensor-core / routing GEMM | 985.000 | 9.2410 | 44.94 |
| DSA / FlashMLA attention | 552.000 | 4.6373 | 22.55 |
| DeepEP low-latency communication | 300.000 | 3.9442 | 19.18 |
| Norm / quant / elementwise | 1128.000 | 2.6176 | 12.73 |
| Other graph work | 76.000 | 0.1208 | 0.59 |

## Communication evidence

Inside the Graph, DeepEP low-latency dispatch/combine accounts for `240,000` launches and `3155.3667` summed GPU-ms across all ranks/replays (`19.18%` of Graph summed kernel time).

| Kernel | Calls/rank/step | Sum ms/rank/step |
|---|---:|---:|
| `combine` | 150.000 | 2.4003 |
| `dispatch` | 150.000 | 1.5439 |

Outside the Graph, dynamic DP metadata contributes `792` NCCL AllGather kernels = exactly `99/rank`, with `0.0495` ms summed duration/rank/control-gap on average. This is separate from DeepEP model communication.

## Static-balanced-DP removal evidence

All `792` of `792` inter-replay gaps match the same D2H byte sequence: `[128, 4, 128, 8, 8, 8, 128, 64]`.

- The first `128 B` copy is sampling output and is not a static-DP target.
- The remaining seven copies total `348 B/rank/control-gap`; they correspond to gathered DP metadata, `tolist()` and three `item()`-style reductions.
- Exact DP-metadata D2H count: `5544` total = `693/rank` = `7/rank/control-gap`; bytes `275,616` total.
- Every one of those copies correlates to `cudaMemcpyAsync`; next-host-API counts are `{"cudaStreamSynchronize_v3020": 5544}`. The expected result is therefore seven `cudaMemcpyAsync` plus seven `cudaStreamSynchronize` calls removed per rank/control-gap.
- Across all 792 gaps, those seven-copy groups account for `16.2382` ms of GPU copy-engine time, `58.1484` ms in the correlated host copy APIs, and `43.7911` ms in the immediately following host synchronizations. These are summed evidence counters, not additive critical-path savings.
- The static path also removes the `torch.distributed.all_gather_into_tensor` GPU payload exchange: one NCCL AllGather per rank/control-gap, plus its local/fallback tensor materialization. Do not add these summed durations as if they were all serial critical-path time.

Source corroboration: `D:\work\agent4kernel\.tmp\glm52_m16_static_current_merge\python\sglang\srt\managers\scheduler_components\dp_attn.py`, especially lines 91-123 and 220-299.

## Top eager interstitial kernels

| Rank | Kernel | Calls/rank/control-gap | Sum ms/rank/control-gap |
|---:|---|---:|---:|
| 1 | `ncclDevKernel_AllGather_RING_LL [534f665c]` | 1.000 | 0.0495 |
| 2 | `get_mla_metadata_kernel [67b76ae8]` | 1.000 | 0.0283 |
| 3 | `_fused_dsa_decode_metadata_kernel [f9c40f78]` | 1.000 | 0.0217 |
| 4 | `reduce_kernel [f34b8870]` | 1.000 | 0.0108 |
| 5 | `elementwise_kernel [6f81a169]` | 6.000 | 0.0066 |
| 6 | `reduce_kernel [0adbdb28]` | 2.000 | 0.0043 |
| 7 | `vectorized_elementwise_kernel [5dc147c7]` | 3.000 | 0.0039 |
| 8 | `index_elementwise_kernel [57510908]` | 1.000 | 0.0033 |
| 9 | `index_elementwise_kernel [babe1206]` | 1.000 | 0.0029 |
| 10 | `index_elementwise_kernel [a31d3676]` | 1.000 | 0.0029 |
| 11 | `index_elementwise_kernel [f43588de]` | 1.000 | 0.0028 |
| 12 | `reduce_kernel [415c0cb8]` | 1.000 | 0.0024 |
| 13 | `DeviceSelectSweepKernel [d4cc0f70]` | 1.000 | 0.0020 |
| 14 | `topk_plan [d39f6076]` | 1.000 | 0.0020 |
| 15 | `sm100_paged_mqa_logits_metadata [2a2e80d7]` | 1.000 | 0.0018 |
| 16 | `alloc_decode_kernel [d6ebbf80]` | 1.000 | 0.0017 |
| 17 | `vectorized_elementwise_kernel [e28ac039]` | 1.000 | 0.0016 |
| 18 | `vectorized_elementwise_kernel [15f8c2f3]` | 1.000 | 0.0016 |
| 19 | `unrolled_elementwise_kernel [aee2c35f]` | 1.000 | 0.0015 |
| 20 | `DeviceReduceSingleTileKernel [51afa87b]` | 1.000 | 0.0014 |

## Interpretation limits

- Summed kernel duration is not latency because streams overlap.
- Active-union collapses overlapping GPU intervals but is still a utilization proxy, not a critical-path attribution.
- The enclosing 100-replay horizon contains 99 inter-replay control gaps by construction; steady-state launch count is therefore 3041+31=3072, while the finite-window normalization is 3071.69.
- NSys perturbs execution; endpoint throughput must come from the unprofiled formal N=5 run.
- Only the seven post-sampling D2H copies are attributed to dynamic DP metadata. The first 128-B sampling D2H is explicitly excluded from the static-DP removal claim.

## Reproduction

```powershell
& 'C:\Users\wwxq\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe' `
  'D:\work\agent4kernel\reports\analyze_glm52_native_m16_nsys.py' `
  --sqlite 'D:\work\temp_nsys_reports\glm52_native_req128_m16_graph16_deepep_ll_20260817\baseline_nsys\req128_100k_1k_cap128_native_m16_graph16_deepep_ll.sqlite' `
  --audit 'D:\work\temp_nsys_reports\glm52_native_req128_m16_graph16_deepep_ll_20260817\baseline_nsys\NSYS_FINAL_AUDIT.json' `
  --manifest 'D:\work\temp_nsys_reports\glm52_native_req128_m16_graph16_deepep_ll_20260817\baseline_nsys\req128_100k_1k_cap128_native_m16_graph16_deepep_ll.manifest.txt' --stats 'D:\work\temp_nsys_reports\glm52_native_req128_m16_graph16_deepep_ll_20260817\baseline_nsys\req128_100k_1k_cap128_native_m16_graph16_deepep_ll.stats.csv' `
  --source 'D:\work\agent4kernel\.tmp\glm52_m16_static_current_merge\python\sglang\srt\managers\scheduler_components\dp_attn.py' `
  --json 'D:\work\agent4kernel\.tmp\glm52_native_m16_nsys_analysis\GLM52_NATIVE_M16_NSYS_ANALYSIS.json' --markdown 'D:\work\agent4kernel\.tmp\glm52_native_m16_nsys_analysis\GLM52_NATIVE_M16_NSYS_ANALYSIS.md' --sql 'D:\work\agent4kernel\.tmp\glm52_native_m16_nsys_analysis\GLM52_NATIVE_M16_NSYS_REPRO.sql'
```

Reusable SQL is in `D:\work\agent4kernel\.tmp\glm52_native_m16_nsys_analysis\GLM52_NATIVE_M16_NSYS_REPRO.sql`. Full kernel names and all per-device/API counters are in `D:\work\agent4kernel\.tmp\glm52_native_m16_nsys_analysis\GLM52_NATIVE_M16_NSYS_ANALYSIS.json`.
