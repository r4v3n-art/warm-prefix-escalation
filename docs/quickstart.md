# Run it yourself

Run these commands from the repository root. Start with the offline checks. Live inference is optional and does not reproduce the archived timings on different hardware.

## 1. Verify the paper and results (no models)

**Native Linux or macOS:** requires Python 3.9+, Bash, and `sha256sum` or `shasum`.

```sh
bash scripts/replay.sh
```

Install [Elan](https://lean-lang.org/install/) and run `bash scripts/verify.sh` to also build Lean and print the checked signatures and axiom reports. To build the PDF, see [paper/README.md](../paper/README.md). The replay is read-only: it checks the public artifact hashes and verifies the generated table bytes without calling inference.

**Docker on Linux or macOS:** no host Python or GPU needed.

```sh
docker build -t paper3-replay .
docker run --rm --network=none --read-only --cap-drop=ALL --security-opt=no-new-privileges \
  --mount "type=bind,source=$PWD,target=/repo,readonly" paper3-replay
```

The image does not contain the checkout, model weights, or caches. This container is only for offline evidence checks; live MLX must run natively on Apple Silicon for Metal access.

## 2. Install and test the MLX runtime (no model downloads)

On a native Apple Silicon Mac, install [uv](https://docs.astral.sh/uv/getting-started/installation/), then:

```sh
uv venv --python 3.14 .venv-mlx
uv pip install --python .venv-mlx/bin/python -r requirements-paper3-mlx.txt
.venv-mlx/bin/python -m pytest -q tests/test_coding_verifier.py tests/test_exp_e_runtime.py tests/test_mlx_rollback.py
```

These tests cover result extraction, routing/telemetry, and rollback on a tiny randomly initialized MLX model. No Torch or full model weights are needed.

## 3. Run the live E2 reviewer smoke

This is a four-arm smoke on one task (`interval-merger`), not the 40-task sweep. Use an Apple Silicon Mac with enough RAM and disk for the ~18 GB dense model plus its cache (tested on a 64 GB M4 Max), running Docker, and a separate CUDA host for the 8B tier. Keep server ports loopback-only. One 8B slot suffices for this smoke. Use only a **dedicated** server: the cache preflight clears saved state from the selected slots. Do not direct it at a shared inference service.

**On the Mac**, fetch the pinned MLX snapshot and build a new cache:

```sh
dense_snapshot="$(.venv-mlx/bin/python -c 'from huggingface_hub import snapshot_download; print(snapshot_download("mlx-community/Qwen3-32B-4bit", revision="bcaaf7f538adf166c1080a2befdb4f6019f66639", ignore_patterns=[".gitattributes", "README.md"]))')"
run_dir="$(mktemp -d "${TMPDIR:-/tmp}/paper3-e2.XXXXXX")"
.venv-mlx/bin/python -m experiments.paper3.bootstrap_dense_cache --dense-snapshot "$dense_snapshot" --output "$run_dir/dense.safetensors"
image_id="$(bash scripts/reviewer-verifier-image.sh)" && export PAPER3_VERIFIER_IMAGE="$image_id"
```

The bootstrap checks the frozen prefix token hash, then checks cold/warm and rollback logit parity. It needs no 4B weights, historical warm cache, or previous reverse-run state. Save the provenance JSON beside the new cache. The reviewer verifier uses the pinned public ARM64 Python image instead of the original local image. It retains the same Docker isolation and runs a preflight; never run generated code directly on the host.

**On the CUDA host**, use a CUDA build of [llama.cpp](https://github.com/ggml-org/llama.cpp) (recorded E2 build: b12832 / `2477ee0b6`). Download `Qwen3-8B-Q4_K_M.gguf` from the [pinned snapshot](https://huggingface.co/Qwen/Qwen3-8B-GGUF/tree/7c41481f57cb95916b40956ab2f0b139b296d974); its SHA-256 is `d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785`. Run these from a checkout on that host, in separate terminals:

```sh
mkdir -p "$HOME/paper3-reviewer-slots"
llama-server --model /path/to/Qwen3-8B-Q4_K_M.gguf --alias qwen3-8b-q4km \
  --host 127.0.0.1 --port 8020 --parallel 1 --ctx-size 11264 --gpu-layers 99 \
  --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 --metrics --slots \
  --slot-save-path "$HOME/paper3-reviewer-slots" --cache-ram 0 --threads 4
```

```sh
python3 runtime/gpu_telemetry_server.py --port 8021
```

**Back on the Mac**, in a separate terminal forward the ports (replace `cuda-host` with your SSH host):

```sh
ssh -NT -o ExitOnForwardFailure=yes -L 127.0.0.1:18020:127.0.0.1:8020 \
  -L 127.0.0.1:18021:127.0.0.1:8021 cuda-host
```

In the terminal that set `run_dir`, `dense_snapshot`, and `PAPER3_VERIFIER_IMAGE`:

```sh
.venv-mlx/bin/python -m experiments.paper3.exp_e2_8b_to_32b_runtime \
  --small-url http://127.0.0.1:18020/v1 --small-model qwen3-8b-q4km \
  --small-build b12832/2477ee0b6 --small-telemetry-url http://127.0.0.1:18021/gpu \
  --dense-snapshot "$dense_snapshot" --reviewer-cache "$run_dir/dense.safetensors" --dedicated-small-endpoint \
  --smoke-task interval-merger --concurrency 1 --output "$run_dir/e2.json"
```

Review `e2.json` and `e2.md` in the scratch directory. The smoke checks the cold miss and warm prefix hit, records the rebuilt cache and verifier identities, and grades all four arms. Pass counts and timings are observations, not preflight requirements. To also exercise escalation, repeat the command with `--smoke-task topological-order` and a different `--output`. Stop the dedicated server, telemetry process and SSH tunnel after testing.

For original experiment layouts, CLI entry points, other pinned snapshots, and the difference between a reviewer smoke and an archival replay, see [the benchmark map](evidence.md). The private original orchestration is not part of this release.
