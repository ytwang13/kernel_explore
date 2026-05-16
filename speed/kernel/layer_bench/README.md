# FFN kernel learning (`layer_bench`)

Layer-level benchmarks for **MixFFN** (low-rank SVD + W8A8 Triton kernels) against baselines, with **flash decoding** attention paths and optional **CUDA graph** timing. All entry points live under `speed/kernel/layer_bench/`.

## Layout

| Path | Role |
|------|------|
| [`do_exp/`](do_exp/) | Experiment drivers: end-to-end layer bench, autotune, provider wiring |
| [`ffn_kernel/`](ffn_kernel/) | MixFFN and reference FFN kernels (Triton + `gemm_int8`) |
| [`fd_kernel/`](fd_kernel/) | Flash decoding (FP16 and INT8 latent per-head, two-stage) |
| [`gemm_int8_graph_patch/`](gemm_int8_graph_patch/) | Patched `gemm_int8` sources for CUDA-graph-safe workspace allocation |
| [`support_gemm_int8_graph.sh`](support_gemm_int8_graph.sh) | Applies the graph patch into `speed/third_party/gemm_int8` |
| [`bench_layer_do_exp.sh`](bench_layer_do_exp.sh) | Example shell driver (env vars + autotune + `run_bench.py`) |

### `do_exp/` — experiments

- **`run_bench.py`** — Main benchmark: sweeps batch size, context length, FFN rank/SVD ratios, attention backends, and writes CSV/plots under `results/`.
- **`run_autotune.py`** — Triton autotune for attention + MixFFN kernels; writes best-config caches used by `run_bench.py`.
- **`mixffn.py`** — Provider helpers for `ref_w8a8` and `mixffn`.
- **`baseline.py`** — FP16 eager / flash / PaLU attention baselines.

Providers (FFN):

- **`ref_w8a8`** — Reference W8A8 FFN path.
- **`mixffn`** — Mixed low-rank SVD + dense branches (`mix_ffn_kernel.py`).

### `ffn_kernel/` — MixFFN kernels

- **`mix_ffn_kernel.py`** — Triton kernels: RMSNorm+quant, dual-branch gate/up (SVD + dense), SwiGLU, down-proj, and fused `mixffn_ffn`. Exposes `NAME` / `KERNELS` for autotune.
- **`baseline_kernel.py`** — `Int8AttentionBlock`, `FP16LayerBaseline`, `PaluAttentionBlock`, mock infer state for layer bench.
- **`utils.py`** — Autotune config grids, `bench_ms` (eager / `cuda_graph`), cache I/O, attention kernel registration.

### `fd_kernel/` — flash decoding

Two-stage flash attention used in decode benchmarks (latent KV, per-head, optional RoPE):

- **`flash_decoding.py`** — High-level `token_decode_attention_*` entry points.
- **`flash_decoding_stage1.py`**, **`flash_decoding_stage2.py`** — Standard FP16 flash decode.
- **`flash_int8_latent_per_head_decoding_rope_stage1.py`** — INT8 latent stage-1 (used by `ffn_kernel.utils` for WSVD attention).
- **`flash_latent_per_head_decoding_rope_stage1.py`**, **`flash_latent_per_head_decoding_stage2.py`** — FP16 latent variants.

## Setup

From the repository root (verified install flow):

```bash
git submodule update --init --recursive
conda create -n kernel_learn python=3.10 -y
conda activate kernel_learn
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu126
# --force-reinstall
cd speed/third_party/fasthad
pip install -e . --no-build-isolation

cd ../gemm_int8
# cd speed/third_party/gemm_int8
export CUDA_HOME=/usr/local/cuda
echo $CUDA_HOME
pip install cmake ninja

# CUDA-graph-safe gemm_int8 (allocates CUTLASS workspace via PyTorch allocator)
cd ../../kernel/layer_bench
bash support_gemm_int8_graph.sh
cd ../../third_party/gemm_int8

./build.sh
pip install -e . --no-build-isolation

cd ../../..
pip install pytest matplotlib
pip install -e . --no-build-isolation
```

The graph patch replaces `bindings.cpp`, `gemm.cu`, `gemm.h`, and `gemm_int8/__init__.py` in the submodule so INT8 GEMM workspace comes from PyTorch’s CUDA allocator (required for CUDA graph capture during `bench_mode=cuda_graph` / `stage_bench_mode=cuda_graph`). Re-run `support_gemm_int8_graph.sh` and rebuild `gemm_int8` after updating the submodule.

## Running benchmarks

Set `ROOT_DIR` to your clone (the example script defaults to a machine-specific path). From the repo root:

```bash
export ROOT_DIR=/path/to/kernel_learning
export CUDA_VISIBLE_DEVICES=0

# Optional: autotune per batch size, then benchmark with cached configs
export AUTOTUNE_FIRST=1
export BEST_CONFIG_PATH=do-exp-mixffn-autotune

bash speed/kernel/layer_bench/bench_layer_do_exp.sh
```

Direct Python entry (same as the shell script’s final step):

```bash
cd "$ROOT_DIR"
python speed/kernel/layer_bench/do_exp/run_bench.py \
  --providers ref_w8a8 mixffn \
  --attention-backends fp16_flash \
  --batch-sizes 1,16,32 \
  --context-lens 1,256,1024,8192 \
  --stage decode \
  --ffn-rank-ratios 0.5,0.7,0.9 \
  --ffn-svd-ratios 0.1,0.5,0.9 \
  --bench-mode eager \
  --output-dir speed/kernel/layer_bench/results \
  --output-name do_exp_mixffn_layer_speedup_vs_fp16
```

Autotune only:

```bash
python speed/kernel/layer_bench/do_exp/run_autotune.py \
  --providers ref_w8a8 mixffn \
  --batch-sizes 32 \
  --best-config-path do-exp-mixffn-autotune
```

### Useful environment variables (`bench_layer_do_exp.sh`)

| Variable | Default | Meaning |
|----------|---------|---------|
| `PROVIDERS` | `ref_w8a8 mixffn` | FFN providers to benchmark |
| `ATTENTION_BACKENDS` | `fp16_flash` | Attention implementation |
| `CONTEXT_LENS` | `1,256,1024,8192` | KV cache lengths |
| `BATCH_SIZES` | `1,16,…,256` | Batch sizes |
| `STAGE` | `decode` | Decode-stage layer bench |
| `FFN_RANK_RATIOS` / `FFN_SVD_RATIOS` | `0.5,0.7,0.9` / `0.1,0.5,0.9` | MixFFN low-rank grid |
| `BENCH_MODE` | `eager` | `eager` or `cuda_graph` |
| `STAGE_BENCH` | `0` | `1` enables per-stage FFN timing |
| `STAGE_BENCH_MODE` | `cached` | `cached` or `cuda_graph` for stage breakdown |
| `AUTOTUNE_FIRST` | `0` | `1` runs `run_autotune.py` per batch size first |
| `BEST_CONFIG_PATH` / `BEST_CONFIG_PATHS` | — | Autotune cache prefix / explicit cache list |
| `OUTPUT_DIR` / `OUTPUT_NAME` | `…/results`, `do_exp_mixffn_layer_speedup_vs_fp16` | Result paths |

Results land under `speed/kernel/layer_bench/results/` unless `OUTPUT_DIR` is overridden.

## Notes

- `benchmark_triton_int8_layer.py` at the `layer_bench` root implements the CLI used by `run_bench.py` / `run_autotune.py`.
- MixFFN stage timing (`STAGE_BENCH=1`) is supported for provider `mixffn` only.
- Triton cache dirs can be set via `TRITON_CACHE_DIR`, `TRITON_OVERRIDE_DIR`, and `TRITON_DUMP_DIR` (see `bench_layer_do_exp.sh`).
