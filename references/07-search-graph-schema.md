# Lightweight search topology format

The search graph is a navigation and workflow record, not an experiment result
store, scheduler, state machine, or promotion policy. Read
`09-record-ownership.md` before adding fields that may belong to another
record type.

## Initialization

```text
<python> scripts/init_optimization_workspace.py /path/to/run \
  --project-id glm52-decode \
  --created-at 2026-08-18T12:00:00Z
```

The initializer creates the baseline contract, baseline version manifest,
search graph, and empty directories without overwriting an existing workspace.

## Search graph v2

The top-level fields are:

- `schema_version`: `"2.0"` for the ownership-separated graph.
- `record_kind`: `"search_graph"`.
- `project_id` and `updated_at`.
- `baseline`: paths to the baseline contract and baseline version manifest.
- `stages`: optional project-defined labels.
- `rounds`: zero or more groups of candidate nodes.

A candidate node may contain:

```yaml
- id: candidate-example
  record: candidates/candidate-example/candidate.yaml
  parent_candidate_ids: []
  implementation_order: 0
  state: proposed
```

The node owns topology, optional implementation order, and workflow state. The
referenced candidate record owns the title, hypothesis, proposed change, scope,
and risks. Version manifests, experiments, decisions, and experience records
refer to candidate IDs without embedding their contents in the graph.

Candidate count, stage order, workflow state vocabulary, and implementation
order remain project choices. The graph may have no active candidate.

## Safe YAML subset

The validator accepts a deterministic subset:

- two-space-indented mappings and sequences;
- JSON-compatible double-quoted strings and YAML single-quoted strings;
- ordinary plain scalars and strict JSON flow collections;
- no tabs, duplicate keys, aliases, anchors, tags, merge keys, block scalars,
  or multi-document markers.

In block context, a colon is a mapping delimiter only when followed by
whitespace or end-of-line. URI and digest scalars such as `https://...` and
`sha256:...` therefore remain strings. In single-quoted strings, `''` encodes
one quote and backslashes remain literal.

## Validator scope

The validator checks serialization safety, basic graph structure, unique IDs,
optional ordering, and declared core paths. It does not choose candidates,
validation thresholds, profiler scope, or promotion decisions.

```text
<python> scripts/validate_search_graph.py \
  <run>/search/search-graph.yaml \
  --workspace-root <run> \
  --check-paths-exist
```

The optional `--previous` check detects removed round/candidate IDs and rewritten
explicit history prefixes. It remains an audit aid rather than a state machine.

## Migration from graph v1

For each embedded candidate:

1. Move hypothesis and proposed change to `candidates/<id>/candidate.yaml`.
2. Move implementation identity to a version manifest.
3. Move measurements and artifact references to one or more experiment records.
4. Move acceptance or rejection reasoning to a decision record.
5. Leave only the candidate ID, record path, parent IDs, optional order, and
   workflow state in the search graph.

Do not preserve duplicate machine-readable metrics merely for compatibility;
keep the old graph as a snapshot when historical reconstruction matters.
