# Lightweight optimization workspace

Keep mutable project records outside this Skill. The initializer creates a conventional layout; use the parts that help the project and add model-specific directories when needed.

```text
<optimization-root>/
├── baseline/
│   ├── baseline-config.yaml
│   └── logs/
├── search/
│   ├── search-graph.yaml
│   └── snapshots/
├── candidates/<candidate-id>/
│   ├── candidate-report.md
│   ├── commands/
│   ├── logs/
│   └── profiles/
│       ├── nsys/<capture-id>/
│       └── ncu/<capture-id>/
├── versions/<version-id>/version-manifest.yaml
├── results/<version-id>/
│   ├── experiment-summary.md
│   └── raw/
└── experience/<version-id>/experience.md
```

Run `scripts/init_optimization_workspace.py` when this skeleton is useful. The destination must not already exist because the script avoids overwriting project state. Do not store live project paths or credentials in the Skill's `assets/` or `references/`.

## Use the layout as a convention

- Give candidates, versions, and captures stable IDs that do not encode a claimed speedup.
- Create a candidate directory only when it has a useful report, commands, small logs or summaries, or profiler evidence. Treat it as a lightweight experiment record, not a source-code home. `assets/candidate-report.template.md` is an optional starting point.
- Keep the actual implementation in its normal source worktree. In `candidate-report.md`, record a commit, branch, patch location, build identity, or source fingerprint instead of copying the complete implementation under `candidates/`.
- Create a version manifest for implementations worth identifying independently. Several related candidates may share a version when the combined interaction is what was tested.
- Put raw endpoint output under `results/` and profiler captures under the candidate that motivated or produced them: `candidates/<candidate-id>/profiles/nsys/<capture-id>/` or `candidates/<candidate-id>/profiles/ncu/<capture-id>/`.
- Use a fresh capture ID instead of overwriting a report that may still matter.
- Store concise reusable conclusions in `experience/<version-id>/experience.md`; positive, neutral, negative, and inconclusive notes are all welcome. Identify the corresponding candidate or candidates and link the exact NSys/NCU capture paths used for each conclusion. `assets/version-experience.template.md` is an optional starting point.
- Record hashes or immutable artifact locations when reproducibility or transfer matters. Large reports may remain in an external artifact store if the record includes a stable URI/path and retrieval context.

These are organizational recommendations, not prerequisites for continuing the search. A cheap failed build does not need empty NSys/NCU directories, and an unimplemented idea does not need a version.

## Search record

Treat `search/search-graph.yaml` as an explicit experiment notebook rather than an execution controller. It may record:

- baseline identity;
- one or many candidate ideas;
- relationships or source parents when useful;
- implementation and measurement status in project-chosen terms;
- links to commands, results, profiles, and experience notes;
- observations, decisions, and follow-ups.

The graph does not need a selected candidate, priority, score, fixed candidate count, implementation order, or terminal accept/reject state. Preserve snapshots or use version control when historical reconstruction matters. A validator should check syntax and link integrity without deciding experimental policy.

## Suggested evidence by claim

Retain evidence in proportion to what is being claimed:

| Claim | Useful artifacts |
|---|---|
| Idea only | hypothesis or note |
| Build/integration result | source fingerprint, patch, build command, log |
| Correctness result | exact command, input identity, raw outputs, comparison method |
| End-to-end performance result | deployment/workload contract, raw samples, timing method, summary |
| Launch/overlap/communication cause | matched candidate NSys report and analysis |
| Kernel MFU/SOL cause | matched candidate NCU report, metric selection, FLOP/byte assumptions |
| Published or handed-off best | version manifest, important hashes, reproduction commands |

The user-defined validation protocol determines which rows apply and how many runs or comparisons are required.

## Profiler capture notes

For NSys, it is often useful to retain the capture command, profiler version, capture window, raw `.nsys-rep`, exported statistics or SQLite, and analysis notes under the relevant candidate. When CUDA Graph is active, record whether Graph nodes were traced and how complete replay windows were selected.

For NCU, it is often useful to retain the command, profiler version, metric set, kernel/launch selection, replay mode, raw `.ncu-rep`, and the assumptions behind MFU/SOL calculations under the relevant candidate.

In each `experience/<version-id>/experience.md`, name the version manifest, the candidate records included in that version, and the relative paths of the captures supporting the conclusions. This keeps experience tied to the tested implementation and lets a reader move directly from a lesson to its raw profiler evidence.

These lists are prompts, not mandatory contents. Collect a profiler only when it can answer the current question or when the user requests it.

When multiple agents work concurrently, use separate source worktrees for code changes that may conflict, separate candidate directories for experiment records, and coordinate access to shared measurement GPUs.
