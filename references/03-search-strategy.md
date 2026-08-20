# Lightweight end-to-end search strategy

Use this reference as a set of heuristics, not as a scheduler or state machine. The user-defined serving workload is the unit of success.

## Keep a small explicit record

Initialize the project workspace with `scripts/init_optimization_workspace.py` and use `search/search-graph.yaml` to record candidate topology and workflow state. It may contain one candidate or many, and it may have no currently selected candidate.

For each idea worth retaining, keep each fact in its canonical owner:

- candidate YAML: what change was considered and why it might affect the endpoint;
- search graph: candidate relationships and project-defined workflow state;
- version manifest: the exact source/build implementation that was tested;
- experiment YAML: workload, commands, observations, and evidence artifacts;
- decision YAML: accept, reject, retain, defer, or other project-defined outcome;
- experience YAML/Markdown pair: one reusable conclusion, applicability, and follow-up questions.

Do not require candidate ranking, priority, scores, fixed counts, implementation order, time budgets, or a single active candidate. Several ideas may be investigated together when their interaction is the hypothesis; independent worktrees may explore alternatives concurrently. Keep unrelated changes separate when causal attribution matters.

Use `assets/search-graph.template.yaml` and `references/07-search-graph-schema.md` as record-format aids. Validation should catch malformed records, not dictate which optimization to pursue or whether enough experiments have been run.

## Iterate for information

A compact loop is usually enough:

1. Inspect the current endpoint and the evidence relevant to the suspected bottleneck.
2. State a falsifiable hypothesis and the expected observable signature.
3. Implement or instrument the smallest useful change, or combine changes when the interaction itself is under study.
4. Run the cheapest user-approved correctness/performance check that answers the question.
5. Collect NSys or NCU when it will distinguish plausible causes.
6. Record the observation in a new experiment; create a decision record only
   when the project makes a decision, then choose the next action.

Favor short feedback cycles. Do not remain on one implementation merely because it already consumed effort, but do not impose a fixed number of variants or attempts. Broad fusion can temporarily regress; investigate whether the wider boundary exposes recoverable launch, layout, occupancy, synchronization, or communication costs before reverting.

## Two search lenses

The labels below are reusable tags, not ordered phases or gates. A version can use either or both, and the search can move between them repeatedly.

### Boundary, control, and communication localization

Draw the hot producer-to-consumer chain, including metadata, layout transforms, communication, reductions, and Host decisions. Ask:

- Can a consumer read the producer's native, paged, quantized, or communication-ready layout?
- Is an intermediate materialized only for the next reduction, top-k, pack, or reorder?
- Does the Host read device state only to choose the next launch?
- Can masks, routing, counts, offsets, page maps, or scheduling state stay on GPU?
- Can sender and receiver layouts be co-designed to remove pack/unpack or synchronization?
- Can weights, handles, workspaces, streams, and descriptors be bound or allocated once?

Useful boundary sizes include a whole layer, attention block, MoE block, or producer→communication→consumer chain. Retain genuine GEMM, collective, and global-dependency boundaries when semantics require them; an external single executor does not imply one physical CUDA kernel.

Use endpoint measurements and, when useful, NSys to understand launch count, CUDA API synchronization, transfers, Graph nodes, GPU idle gaps, active-union, communication handoffs, and rank skew. Fewer launches or shorter summed kernels are explanatory signals rather than proof of an endpoint win.

### Fused-operator MFU/SOL tuning

For the production shapes that matter, estimate algorithmic FLOPs and compulsory bytes with explicit dtype, sparsity, and hardware assumptions. Use appropriate profiler evidence to inspect:

- achieved compute and memory throughput;
- relevant MFU/SOL ratios;
- waves/SM, occupancy, registers, shared/local memory, and spills;
- barriers, stalls, instruction/shuffle count, and memory behavior;
- communication payload, fabric behavior, and compute/communication overlap;
- eager versus CUDA Graph behavior for the approved deployment.

Possible experiments include tiling, CTA/warp assignment, vectorization, staging and pipeline depth, persistent scheduling, online reductions/top-k, quantization prologues/epilogues, consumer-native layouts, specialization, and communication chunking.

Return to the endpoint after kernel work. Lower operation count, higher occupancy, higher SOL, or a faster isolated kernel may not improve serving when the saved work was hidden or a downstream path regressed.

## Select the next experiment contextually

Use judgment rather than a prescribed score. Helpful questions include:

- How much critical-path time could this idea plausibly remove?
- Will the saving be exposed or hidden by overlap?
- Can a small experiment distinguish competing explanations?
- Does the idea expand the future search space?
- Is correctness risk manageable and rollback easy?
- Does the target workload differ enough to justify specialization?

Do not combine results from different request counts, per-rank batches, graph modes, topologies, or cache/sequence semantics unless the comparison explicitly models that difference.

## Preserve lessons lightly

Keep evidence proportional to the claim. A build failure may need only the patch and log; a claimed endpoint improvement usually needs raw samples and the comparison contract; a causal kernel claim benefits from matched profiler evidence. The user-approved validation protocol decides what is sufficient.

Positive, neutral, and negative outcomes can all be useful. A concise experience note may include:

```text
candidate, version, experiment, and decision IDs
reusable observation or lesson
interpretation and alternatives
applicability and cautions
```

Follow the IDs to obtain the canonical hypothesis, implementation, measurements,
and artifact paths. Do not make the experience note a second structured owner.

For IR-driven work, first reconstruct C3-REIR and create observations that map
canonical evidence to stable IR anchors. Retrieve or create a Recipe only after
that diagnosis. The Recipe contains its Primitive pipeline; missing steps are
explicit development tasks and target IR can guide backend changes without
claiming that the backend already realizes it. See references 10 through 12.

Use `references/04-profile-evidence-guide.md`, `05-optimization-patterns.md`, `06-negative-results.md`, and `evidence-catalog.yaml` as an external hypothesis library. Revalidate historical lessons on the current workload rather than copying their speedups.
