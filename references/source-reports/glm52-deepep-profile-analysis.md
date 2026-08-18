# GLM-5.2 M16 DeepEP low-latency NSys analysis

## Scope and exactness

The three frozen traces use the same Req128 / DP8 local-M16 / CUDA-Graph max-bs16 / DeepEP low-latency workload. For every `(deviceId, graphNodeId)`, the first 100 GPU occurrences are retained and occurrence k is replay k. Every retained replay has the canonical Graph-node count; post-stop partial nodes are excluded.

Percentiles use linear R-7 interpolation. Kernel-duration sums and active-union values are distinct: sums may double-count overlap.

| Variant | Graph nodes/replay | Exact replays | SQLite SHA-256 |
|---|---:|---:|---|
| Native | 3041 | 800 | `97c4b9235e4cbc9067a78e793fbcbc398d308291ff4bbc074cbfae8f4af04a9b` |
| Static-only | 3041 | 800 | `82a6a0000476f1e4d7dada9163b13cfe067059d2228d25109141daf3cbf9943c` |
| TopK-on-static | 2966 | 800 | `66f33f5a1c55ab27a68c54dfcdf1f0ae8d3eb319997eded737fbeee3d98438b1` |

## DeepEP invocation distribution (all 8 ranks × 100 replays)

| Variant | Kernel | Calls | mean us | p50 us | p95 us | p99 us | max us | CV |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Native | dispatch | 120000 | 10.293 | 12.192 | 14.432 | 15.072 | 245.570 | 1.039 |
| Native | combine | 120000 | 16.002 | 12.512 | 39.297 | 47.745 | 70.529 | 0.659 |
| Static-only | dispatch | 120000 | 10.666 | 12.192 | 14.432 | 15.072 | 3338.396 | 2.475 |
| Static-only | combine | 120000 | 16.012 | 12.512 | 39.360 | 47.872 | 69.088 | 0.659 |
| TopK-on-static | dispatch | 120000 | 10.055 | 12.192 | 14.368 | 15.072 | 3627.762 | 2.156 |
| TopK-on-static | combine | 120000 | 15.983 | 12.480 | 39.424 | 48.032 | 71.328 | 0.663 |

The raw maximum is retained because the requested window is exactly 100 replays. The sensitivity table isolates replays 3–100 because profiler-onset perturbations in replays 1–2 dominate several raw maxima.

| Variant | Kernel | replay3–100 p50/p95/max us | >100 us all / first2 / steady | >1 ms all / first2 / steady |
|---|---|---:|---:|---:|
| Native | dispatch | 12.192/14.432/245.570 | 518/13/505 | 0/0/0 |
| Native | combine | 12.512/39.296/70.529 | 0/0/0 | 0/0/0 |
| Static-only | dispatch | 12.192/14.432/545.733 | 473/14/459 | 11/11/0 |
| Static-only | combine | 12.512/39.360/69.088 | 0/0/0 | 0/0/0 |
| TopK-on-static | dispatch | 12.192/14.368/161.089 | 106/13/93 | 12/12/0 |
| TopK-on-static | combine | 12.480/39.424/71.328 | 0/0/0 | 0/0/0 |

## Per-rank replay sums and rank tails

Individual invocation cells below are `p50 / p95 / max` microseconds over each GPU's exact 100 replays.

| Variant | Kernel | GPU0 | GPU1 | GPU2 | GPU3 | GPU4 | GPU5 | GPU6 | GPU7 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Native | dispatch | 11.968/14.112/219.458 | 12.288/14.496/245.570 | 12.224/14.592/15.776 | 12.416/14.403/188.577 | 12.320/14.464/184.834 | 12.128/14.048/212.258 | 12.064/13.952/219.937 | 12.352/14.784/230.881 |
| Native | combine | 12.064/37.664/65.120 | 12.672/39.939/66.144 | 12.576/39.616/66.433 | 12.576/39.552/67.585 | 12.512/40.705/70.529 | 12.416/38.560/65.217 | 12.480/38.784/67.424 | 12.672/38.944/67.233 |
| Static-only | dispatch | 12.000/14.112/3229.153 | 12.288/14.464/1949.648 | 12.416/14.656/763.876 | 12.416/14.464/2507.313 | 12.320/14.336/2921.082 | 12.064/14.016/3338.396 | 11.872/13.921/334.594 | 12.256/14.784/1466.918 |
| Static-only | combine | 12.065/37.600/64.448 | 12.672/40.064/65.889 | 12.576/39.712/69.088 | 12.576/39.520/68.033 | 12.512/41.024/65.953 | 12.417/38.465/64.128 | 12.448/39.011/65.824 | 12.672/39.008/67.424 |
| TopK-on-static | dispatch | 11.968/14.112/1847.731 | 12.352/14.432/2270.227 | 12.448/14.561/3627.762 | 12.224/14.304/70.753 | 12.224/14.145/1656.142 | 12.128/14.048/1591.598 | 12.096/13.984/3002.643 | 12.288/14.752/1326.247 |
| TopK-on-static | combine | 12.320/37.184/67.329 | 12.576/40.515/68.256 | 12.672/39.392/69.153 | 12.448/39.904/70.081 | 12.608/40.067/71.328 | 12.384/39.072/66.656 | 12.416/39.296/68.000 | 12.480/38.947/66.624 |

The per-rank table exposes persistent rank skew. Each cell is `mean / p95 / max` summed DeepEP milliseconds per replay.

| Variant | GPU0 | GPU1 | GPU2 | GPU3 | GPU4 | GPU5 | GPU6 | GPU7 | slowest mean rank |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Native | 3.895/4.040/4.132 | 4.067/4.204/4.317 | 3.896/4.020/4.127 | 3.970/4.153/4.177 | 4.022/4.139/4.230 | 3.778/3.961/4.101 | 3.812/3.948/3.970 | 4.113/4.286/4.364 | GPU7 (4.113) |
| Static-only | 3.962/4.121/7.017 | 4.127/4.347/5.747 | 4.039/4.221/4.650 | 4.106/4.302/6.254 | 4.108/4.267/6.817 | 3.840/4.046/7.039 | 3.740/3.891/4.045 | 4.090/4.331/5.375 | GPU1 (4.127) |
| TopK-on-static | 3.836/3.959/5.558 | 3.961/4.093/6.015 | 4.054/4.152/7.488 | 3.862/4.024/4.061 | 3.929/4.043/5.651 | 3.764/3.962/5.357 | 3.820/3.916/6.664 | 4.019/4.199/5.287 | GPU2 (4.054) |

| Variant | Kernel | per-collective rank-max p50/p95/max us | rank-spread p50/p95/max us | sum(rank-max) per replay p50/p95/max ms |
|---|---|---:|---:|---:|
| Native | dispatch | 13.568/15.040/245.570 | 3.200/7.776/242.722 | 1.897/1.936/1.968 |
| Native | combine | 24.449/45.920/70.529 | 16.352/39.298/62.913 | 3.960/4.074/4.122 |
| Static-only | dispatch | 13.600/15.040/3338.396 | 3.200/7.744/3331.900 | 1.950/2.086/5.053 |
| Static-only | combine | 24.304/45.922/69.088 | 16.400/39.327/62.624 | 3.965/4.076/4.119 |
| TopK-on-static | dispatch | 13.568/15.040/3627.762 | 3.200/7.744/3621.170 | 1.823/1.864/5.320 |
| TopK-on-static | combine | 24.336/46.080/71.328 | 16.495/39.520/64.096 | 3.965/4.062/4.138 |

## Overlap and critical-path visibility

| Variant | DeepEP sum ms | DeepEP active-union ms | overlap any non-DeepEP | overlap GEMM or attention | DeepEP-exclusive ms | exclusive / Graph active |
|---|---:|---:|---:|---:|---:|---:|
| Native | 3.9442 | 3.9442 | 26.14% | 19.53% | 2.9131 | 16.61% |
| Static-only | 4.0016 | 4.0016 | 25.77% | 19.25% | 2.9705 | 16.88% |
| TopK-on-static | 3.9058 | 3.9058 | 26.43% | 19.74% | 2.8735 | 16.39% |

`DeepEP-exclusive` equals `Graph active-union - active-union with DeepEP intervals removed`. It is the exact interval-visible lower-bound opportunity, but not causal critical-path attribution: Graph dependencies and cross-rank/NVLink completion are not reconstructed by NSys.

### Duration association with compute overlap

| Variant | Kernel | overlap calls / total | overlap-fraction p50/p95 | duration p50 with overlap / without overlap us | global Pearson | within-ordinal Pearson p50/p95 |
|---|---|---:|---:|---:|---:|---:|
| Native | dispatch | 119796 / 120000 | 0.664/0.750 | 12.224/4.255 | 0.2650269911312997 | -0.011/0.388 |
| Native | combine | 0 / 120000 | 0.000/0.000 | 0.000/12.512 | n/a | 0.000/0.000 |
| Static-only | dispatch | 119817 / 120000 | 0.667/0.750 | 12.224/3.871 | 0.08994510449292765 | 0.007/0.387 |
| Static-only | combine | 0 / 120000 | 0.000/0.000 | 0.000/12.512 | n/a | 0.000/0.000 |
| TopK-on-static | dispatch | 119840 / 120000 | 0.665/0.749 | 12.224/3.983 | 0.14400591641413565 | 0.014/0.372 |
| TopK-on-static | combine | 0 / 120000 | 0.000/0.000 | 0.000/12.480 | n/a | 0.000/0.000 |

The overlap/no-overlap duration split is descriptive, not a matched causal comparison: different DeepEP ordinals have different roles and baseline runtimes. The within-ordinal correlations reduce, but do not eliminate, this confounding.

## Grid128 resource evidence

NSys identifies `NVIDIA B300 SXM6 AC` with 148 SMs. Both DeepEP kernels launch grid `(128,1,1)` and block `(1024,1,1)` in all three traces.

| Kernel | registers/thread | registers/block | dynamic shared memory | residency upper bound | grid coverage at 1 CTA/SM | structurally uncovered SMs |
|---|---:|---:|---:|---:|---:|---:|
| dispatch | 60 | 61440 | 0 B | 1 CTA/SM | 86.49% | 20 |
| combine | 54 | 55296 | 204288 B | 1 CTA/SM | 86.49% | 20 |

Grid128 therefore has two simultaneous signals, not a one-sided diagnosis:

- Structural under-coverage: register/shared-memory limits cap these 1024-thread blocks at one CTA/SM, so 128 CTAs can cover at most 128/148 = 86.49% of SMs; 20 SMs receive no DeepEP CTA.
- Potential competition is dispatch-specific: almost every dispatch overlaps a GEMM for part of its lifetime, whereas combine has zero measured overlap with GEMM or attention. On occupied SMs the DeepEP CTA consumes 55,296–61,440 of 65,536 registers (and combine consumes 204,288 of 233,472 shared-memory bytes), leaving little co-residency headroom. A smaller grid can free SMs during dispatch, but combine is predominantly exposed communication and may simply become longer.
- The measured DeepEP-exclusive fraction is roughly three quarters of DeepEP active time, and combine contributes the majority of DeepEP time. This weighs against an aggressive first jump to D64/D48 even though dispatch-side contention remains plausible.
- NSys does not contain achieved occupancy, instruction stalls, NVLink bandwidth, or CTA residency counters. Thus it supports a resource-contention hypothesis and a structural coverage bound, not proof of either achieved low utilization or the optimal grid. NCU plus endpoint A/B is required.

## Candidate order and quantitative gates

1. **D96 first (compiled grid86).** It is the lowest-risk probe: free 42 more SMs than grid128 while retaining 67.2% of current communication CTAs. It directly tests whether overlap contention dominates without jumping to half-grid.
2. **D64 second (compiled grid64).** It leaves 84 SMs without a DeepEP CTA (64 more than grid128) and is the strongest balanced-contention candidate, but halves CTA parallelism; promote it ahead of D96 only if D96 shortens GEMM/attention or Graph active-union while DeepEP tails remain flat.
3. **D48 last (compiled grid43).** It leaves 105 SMs without a DeepEP CTA (85 more than grid128) and retains only 33.6% of grid128 CTAs, so it is a boundary probe for severe contention and has the highest communication-tail risk.

For each candidate, use the same exact 100-replay analysis and require all of:

- Correctness/contract: 8×100 complete replays, exact output vectors, no queue/retraction, 150 dispatch + 150 combine per rank/replay.
- Endpoint: matched N=5, at least 4/5 paired wins and paired median throughput gain >= 0.30%; 0.15–0.30% requires a second N=5 before promotion.
- Communication safety: combined per-rank DeepEP sum p95 <= grid128 p95 × 1.05; per-collective rank-max p95 <= ×1.05; rank-spread p95 <= ×1.10. Report the exact-100 raw max, but gate outliers on replay3–100: no new steady maximum >2× its matched grid128 steady maximum.
- Critical-path proxy: Graph active-union must fall, and any increase in DeepEP-exclusive active-union must be smaller than the reduction in non-DeepEP active-union. Do not promote based only on summed kernel time.
- NCU: no spills; inspect achieved occupancy, SM active, warp stalls and DRAM/NVLink-facing throughput for dispatch/combine. The NSys grid bound alone is insufficient.

## Reproduction

See `GLM52_M16_DEEPEP_PROFILE_REPRO.sql` for the exact Graph and DeepEP extraction queries. The JSON contains every per-rank distribution, rank-tail proxy, shape/resource bound and the 32 worst exact invocations.
