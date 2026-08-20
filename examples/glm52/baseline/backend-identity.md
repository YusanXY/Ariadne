# Backend identity and strict support envelope

The benchmark enters `python -m sglang.launch_server` and uses the experimental GLM-5.2 paths under `scripts/glm52_decode`. The current search base enables exact-M16 static balanced-DP metadata while leaving the other experimental fusion switches disabled.

Supported envelope for the frozen comparison:

- GLM-5.2 FP8, 8×B300, TP8/DP8/EP8/PP1, attention-DP.
- standalone decode role with deterministic fake P→D transfer.
- Req128, explicit route `[16]×8`, local M16, Graph16, buckets `[1,2,4,8,12,16]`.
- context 307200, page64, FP8 E4M3 KV, DeepEP low-latency cap32.
- overlap disabled, DP LM head enabled, legacy custom all-reduce.

Any unsupported mode, different local batch, Graph fallback, queueing, retraction, or mixed active/idle rank pattern invalidates the comparison. The experimental path must raise or the validator must reject the run; it must not silently return to Native.

Accepted static-DP patch chain:

| Patch | SHA-256 |
|---|---|
| `GLM52_M16_STATIC_DP_SAFE_CURRENT_20260817.patch` | `7817a80081aedccb828b6a9a33e2fcab52d50d5d25b9f2191b49676a12b999ea` |
| `GLM52_M16_STRICT_AUDITOR_ON_CORE_20260817.patch` | `189eb850b073be4f2057899906c7261f952fed296fb1eafc25bd60d3ac8f9dc6` |

These patches identify the accepted change, but they are not a complete digest of every pre-existing dirty-worktree file. Reproduction must revalidate outputs rather than assuming commit identity alone is sufficient.

Current harness SHA-256 values observed on B300-M3 on 2026-08-18:

| File | SHA-256 |
|---|---|
| `scripts/glm52_decode/launch_server.sh` | `72653590f10625de823299cf0022ff39f2dbb06b2e09bc333479d83a5b49be0e` |
| `scripts/glm52_decode/run_decode_restart_samples.sh` | `41045104d5c3661008c5b93f8c127a7b5f41efe2822906b43b71d6a2f80d4e43` |
| `scripts/glm52_decode/run_decode_n5.sh` | `60e098c4a7c48245342d5ba63b8826c54fb9154d9f3f33b6447c5aabc2fe991a` |
| `scripts/glm52_decode/run_decode_nsys.sh` | `ae501b9aca9b62a34fdc43cb2706140ed98b8f089049dfca72ae21c1457579b1` |
| `scripts/glm52_decode/validate_decode_result.py` | `4597cd84e322fe384f85a1c9620c0e0c1c7119679dd09309598186812bc26614` |
| `scripts/glm52_decode/audit_m16_server_log.py` | `eca714664d449961eed344835ee31f592805ca97f7923d10927d3fac7671e520` |
