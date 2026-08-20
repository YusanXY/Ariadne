# GLM-5.2 project seed

This directory migrates the reusable configuration from the legacy `glm52`
Skill branch into Ariadne's ownership-separated workspace schema. It is a
starting profile, not current measurement evidence.

Before running an experiment, revalidate:

- remote worktree, model, tokenizer, artifact, and Python paths;
- SGLang repository and exact revision;
- B300 topology, driver, CUDA, compiler, clocks, and machine health;
- effective launch environment, backend identity, and fail-closed behavior;
- workload digest and the user-approved correctness/performance protocol.

The migrated seed includes:

- `baseline/`: GLM-5.2 Req128/local-M16 contract, commands, environments, and
  historical hardware/build notes;
- `versions/glm52-m16-native/`: the historical native implementation identity;
- `backend/targets/`: the historical 8xB300 SM103 target profile;
- `backend/frameworks/`: the SGLang 0.5.12 integration contract to repin;
- `search/search-graph.yaml`: an empty v2 topology for new records.

Historical performance, candidate outcomes, and conclusions remain in the
Skill's `references/source-reports/` material. Create new Candidate, Experiment,
Decision, and Experience records for any new run instead of treating those
reports as current evidence.

Validate this seed from the Skill root with:

```bash
python scripts/validate_workspace.py examples/glm52
python scripts/validate_backend_workspace.py examples/glm52
```
