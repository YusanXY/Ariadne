# Effective launch and benchmark commands

The actual server command is assembled by `scripts/glm52_decode/launch_server.sh`. The stable core is:

```bash
"$RUNTIME/venv/bin/python" -m sglang.launch_server \
  --model-path "$MODEL" --served-model-name GLM-5.2-FP8 \
  --host 0.0.0.0 --port "$PORT" \
  --disaggregation-mode decode --disaggregation-transfer-backend fake \
  --tp-size 8 --dp-size 8 --ep-size 8 --enable-dp-attention \
  --context-length 307200 --page-size 64 \
  --max-running-requests 128 --cuda-graph-max-bs 16 \
  --moe-a2a-backend deepep --deepep-mode low_latency --moe-dense-tp-size 1 \
  --kv-cache-dtype fp8_e4m3 --disable-overlap-schedule --enable-dp-lm-head \
  --trust-remote-code
```

The formal measured request is:

```bash
"$RUNTIME/venv/bin/python" -m sglang.benchmark.one_batch_server \
  --model-path None --base-url http://127.0.0.1:30000 \
  --local-tokenizer-path /var/b300-shared/models/GLM-5.2-FP8 \
  --batch-size 128 --input-len 100000 --output-len 1000 \
  --temperature 0 --dataset-name random-ids --seed 4199 \
  --explicit-dp-routing --fake-prefill --enable-multi-batch \
  --save-output-token-ids --client-stream-interval 64 \
  --skip-warmup --request-timeout 14400
```

Before it, the harness sends the same Req128 request with `--output-len 2`; this is untimed and ensures the second generated token executes a real decode Graph replay.
