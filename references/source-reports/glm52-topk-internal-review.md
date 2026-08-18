# GLM-5.2 M16 fused TopK producer internal review

Date: 2026-08-17 (Asia/Shanghai)

## Scope

Read-only review of the current exact Req128/DP8/local-M16 CUDA-Graph path.
No remote source was edited and no server was launched by this review.

Formal shape and routing ABI:

- physical router shape: `M=16, N=256`, routed `K=8`;
- default Graph buckets: `{1,2,4,8,12,16}`;
- FP32 logits and correction bias, sigmoid ranking, renormalize enabled,
  routed scaling factor `2.5` applied after MoE;
- one GPU-resident `int32` active-row scalar; padded IDs must be `-1`;
- trivial expert placement, EPLB off, shared-expert fusion off.

The formal server log records `enforce_shared_experts_fusion=False` and reports
that shared-expert fusion is disabled. The compiled M16 routed-only TTIR has no
load from `logical_to_physical_ptr` and no shared-layout marker. Therefore
`HAS_STATIC_MAP=False` and `PER_RANK_SHARED=False` are already constant-folded
away for the measured path. Tuning those branches cannot improve this formal
case.

## Evidence and current budget

Evidence locations:

- current producer source:
  `/mnt/b300-shared/home/gjy/sglang_huge/.runtime/glm52_decode_worktree/python/sglang/jit_kernel/moe_fused_gate.py`;
- current routing wrapper:
  `/mnt/b300-shared/home/gjy/sglang_huge/.runtime/glm52_decode_worktree/python/sglang/srt/layers/moe/topk.py`;
- formal Native analysis:
  `D:\work\agent4kernel\.tmp\glm52_native_m16_nsys_analysis\GLM52_NATIVE_M16_NSYS_ANALYSIS.json`;
- current routed-only M16 cubin cache entry:
  `/mnt/b300-shared/home/gjy/sglang_huge/.runtime/glm52_decode_cache/RCMWYZRS64T73NZVJ2CJ46NIXREDUQPMO44LRUZWIKPYI44HMTWA/`;
- exact static+TopK precheck:
  `/mnt/b300-shared/home/gjy/sglang_huge/.runtime/glm52_static_topk_m16_req128_graph16_precheck_20260817_01/`.

| Evidence | Value | Interpretation |
|---|---:|---|
| Native M16 independent mask kernel | 60,000 calls / 8 ranks / 100 steps | exactly 75 calls/rank/step |
| Native M16 mask summed time | 90.197679 ms total | 1.5033 us/call, 0.112747 ms/rank/step |
| Static-only M16 mask average | 1.5032 us/call | confirms the Native number |
| Static-only M16 router average | 3.3375 us/call | closest pre-fusion per-call reference |
| Current fused routed-only cubin | 72 registers/thread, 1 KiB shared, no local/stack | `BLOCK_M=1`, `num_warps=1` |
| Current fused routed-only cubin static size | 3,702 SASS instruction lines | the unrolled K8 reduction is the main internal target |
| Static-only M16 N=5 | median 6760.81 tok/s, mean 6759.036, CV 0.0635% | fresh matched control needed for small deltas |
| Static+TopK M16 precheck | 6738.74 tok/s, one run | exact tokens passed, but it is 0.326% below the static-only median; not a performance pass or failure by itself |

The mask launch is only about 0.113 ms/rank/step of summed work. Even if it is
fully serialized, its expected endpoint budget is around half a percent, not
the historical `+3.93%` headline. In the historical M4 trace, fusion removed
about 60,002 mask launches, reduced summed kernel time from 19.319564 to
19.144622 ms/rank/step, and reduced active union from 15.870512 to 15.793925
ms/rank/step. That endpoint run also changed the Graph warmup to two tokens, so
the full endpoint delta cannot be attributed to TopK.

The historical DSA TopK NCU experiments use B4/L100K/K2048 and test cluster-16
or two-cluster selection. They are not the MoE router producer (`M16/N256/K8`).
Their negative result is useful only as a warning that extra clusters, scratch,
and merge synchronization can overwhelm small-TopK gains; it must not be used
as a quantitative Router-TopK prediction.

## Three isolated variants

Do not combine variants in the first sweep. Each candidate should be measured
against a freshly rebuilt current fused producer with the same PDL policy.

### V1: M16-only `BLOCK_M=1, num_warps=2`

Keep one row per CTA and split the 256 expert lanes over two warps only for
physical `M=16`. Keep `BLOCK_M=1, num_warps=1` for the other five capture
buckets. This directly tests whether halving per-thread lane work beats the
cross-warp reduction/barrier overhead on SM103.

Reject at the NCU gate unless all of the following hold:

- no local-memory spill and no stack allocation;
- registers stay at or below 96/thread and dynamic shared memory stays small;
- exact-M16 Graph-event median improves by at least 5% and at least 0.15 us/call;
- barrier/shared-memory stalls do not replace the saved ALU/reduction work.

Inspect `launch__registers_per_thread`, local spilling, executed instructions,
eligible/active warps, barrier stalls, shared-memory conflicts, and kernel
duration. With only 16 CTAs on a B300, achieved device occupancy alone is not a
useful acceptance metric.

### V2: M16-only `BLOCK_M=2, num_warps=2`

Process two rows per CTA, using eight CTAs instead of sixteen while retaining
sixteen total warps. This may amortize CTA setup and load the 256-element bias
once per two rows without doubling per-thread element ownership. Apply it only
to physical M16; smaller Graph buckets keep the current configuration.

In addition to the V1 gates, inspect TTGIR/NCU to ensure each row reduction is
not converted into an expensive cross-warp shared-memory reduction. Reject if
registers exceed 96/thread, shared wavefront/conflict counters grow materially,
there is any spill, or latency does not beat V1/current. Do not proceed directly
to `BLOCK_M=4, num_warps=4` if V2 fails.

### V3: one tuple reduction per selected expert

Keep the current `BLOCK_M=1, num_warps=1` and replace the manual selection
sequence

1. `tl.max(cur)`,
2. equality mask plus `tl.min(lane_id)` for the lowest-ID tie break,
3. masked `tl.sum(activated)` to recover the payload,

with one custom tuple `tl.reduce` that returns `(best biased value, lowest
expert ID, activated payload)` using the same comparison and tie rule. Repeat
that single associative reduction eight times and mask the winning lane from
`cur` after each selection. This is the highest-upside internal change because
the current loop performs up to 24 row reductions for K8.

The NCU gate requires exact tie behavior, no spill, fewer executed reduction /
shuffle instructions, and the same 5% plus 0.15-us/call latency threshold. Test
adversarial equal scores, NaNs after the existing finite-floor transform,
positive/negative infinities, and random scores. IDs must be bit-exact; weights
must be bit-exact where the reference is bit-exact. Keep routed-sum and
renormalization order unchanged.

If one tiling variant and V3 independently win, combine only those two in a
subsequent fourth experiment and repeat every gate.

## Graph, NSys, and endpoint gates for every surviving variant

1. Direct wrapper correctness for every physical bucket in
   `{1,2,4,8,12,16}` with active counts `0`, `M-1`, and `M`; replay after
   mutating the GPU scalar. Compare eager and Graph IDs/weights and require
   exact `-1` padded sentinels.
2. No fallback: unsupported N/K/layout/placement must still raise.
3. Full-server smoke: 128 vectors of 1,000 tokens exactly match the static-only
   and Native references; strict log audit shows `[16]*8`, Graph true, queue 0,
   retraction 0.
4. Matched Graph-aware NSys: 75 fused router calls/rank/step, zero independent
   `mask_topk_ids_padded_region`, no new eager/D2H work, and exactly 75 fewer
   steady Graph nodes than the static-only graph. Use active-union and temporal
   adjacency, not summed kernel time alone.
5. Fresh paired endpoint N=5: candidate wins at least 4/5 pairs and improves
   median decode throughput by at least 0.15% over the current fused producer.
   This threshold is above the static-only N5 CV and prevents accepting a local
   NCU win that is invisible end to end.

## Producer/consumer dependency decision

The current producer prefetches bias, executes `gdc_wait`, and calls
`gdc_launch_dependents` before renormalization, padded-ID production, and final
stores. `packed_out` is absent in the formal path, so PDL remains enabled. Keep
this policy unchanged while testing V1-V3; changing it at the same time would
confound the kernel-layout result.

The next major consumer is DeepEP dispatch from a binary overlay, and this
review did not find source-level proof of its grid-dependency wait. Current
Graph replay and full-token equality show no observed race, but they are not a
license to signal even earlier or to enable PDL for the packed carrier. If a
matched fused NSys later shows consumer wait/SM residency is harmful, run a
separate correctness-safe `PDL off` ablation, followed by the same Graph and
endpoint gates. Do not treat the slightly shorter producer NCU duration with
PDL off as an endpoint win without NSys/e2e evidence.

## Changes not recommended now

- Do not add a logical-to-physical lookup or shared-layout table: both branches
  are absent from the formal cubin, and a global lookup is slower than the
  shift/add used by the optional EP8 shared layout.
- Do not optimize the optional K9 shared epilogue in this formal sweep. If
  shared-expert fusion is enabled in a future contract, specialize routed K8
  plus one scalar shared store instead of inflating `BLOCK_K` from 8 to 16.
- Do not remove the GPU active-row mask merely because the measured steady
  workload is full M16; Graph16 can legally replay with padded rows outside the
  strict measured window.
- Do not port the DSA K2048 two-cluster/cluster16 design to the N256 router.
- Do not try `num_warps=4`, `BLOCK_M>=4`, runtime autotuning, or Python-side
  dynamic selection before V1/V2 demonstrate that extra warps help SM103.
- Do not enable PDL for `packed_out`; the current source explicitly records
  that its FlashInfer consumer does not wait before reading the carrier.
