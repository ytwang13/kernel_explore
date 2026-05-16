#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=${ROOT_DIR:-/mnt/extdisk/wyt/svd/wsvd}
cd "$ROOT_DIR"

if [ -f /mnt/extdisk/wyt/miniconda3/bin/activate ]; then
  source /mnt/extdisk/wyt/miniconda3/bin/activate wsvd
fi

export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$ROOT_DIR/.triton/cache}
export TRITON_OVERRIDE_DIR=${TRITON_OVERRIDE_DIR:-$ROOT_DIR/.triton/override}
export TRITON_DUMP_DIR=${TRITON_DUMP_DIR:-$ROOT_DIR/.triton/dump}
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-1}

mkdir -p "$TRITON_CACHE_DIR" "$TRITON_OVERRIDE_DIR" "$TRITON_DUMP_DIR"

PROVIDERS=${PROVIDERS:-"ref_w8a8 mixffn"}
ATTENTION_BACKENDS=${ATTENTION_BACKENDS:-"fp16_flash"}
CONTEXT_LENS=${CONTEXT_LENS:-1,256,1024,8192}
BATCH_SIZES=${BATCH_SIZES:-1,16,32,64,128,256}
QUERY_LEN=${QUERY_LEN:-1}
STAGE=${STAGE:-decode}
HIDDEN_SIZE=${HIDDEN_SIZE:-4096}
INTERMEDIATE_SIZE=${INTERMEDIATE_SIZE:-14336}
NUM_HEADS=${NUM_HEADS:-32}
HEAD_DIM=${HEAD_DIM:-128}
ATTENTION_RANK_RATIO=${ATTENTION_RANK_RATIO:-0.5}
WSVD_RANK_RATIO=${WSVD_RANK_RATIO:-$ATTENTION_RANK_RATIO}
PALU_GROUP_SIZE=${PALU_GROUP_SIZE:-4}
PALU_RANK_K=${PALU_RANK_K:-2048}
PALU_RANK_V=${PALU_RANK_V:-2048}
FFN_RANK_RATIOS=${FFN_RANK_RATIOS:-0.5,0.7,0.9}
FFN_SVD_RATIOS=${FFN_SVD_RATIOS:-0.1,0.5,0.9}
ROUND_TO=${ROUND_TO:-64}
REPEAT_TIME=${REPEAT_TIME:-100}
BENCH_MODE=${BENCH_MODE:-eager}
LAYER_MODE=${LAYER_MODE:-sum}
STAGE_BENCH=${STAGE_BENCH:-0}
STAGE_BENCH_MODE=${STAGE_BENCH_MODE:-cached}
FAKE_FP16_CORRECTNESS=${FAKE_FP16_CORRECTNESS:-0}
FAKE_FP16_ATOL=${FAKE_FP16_ATOL:-0.01}
FAKE_FP16_RTOL=${FAKE_FP16_RTOL:-0.0}
FAKE_FP16_FAIL_FAST=${FAKE_FP16_FAIL_FAST:-0}
OUTPUT_DIR=${OUTPUT_DIR:-$ROOT_DIR/speed/kernel/layer_bench/results}
OUTPUT_NAME=${OUTPUT_NAME:-do_exp_mixffn_layer_speedup_vs_fp16}
BEST_CONFIG_PATHS=${BEST_CONFIG_PATHS:-}
AUTOTUNE_FIRST=${AUTOTUNE_FIRST:-0}
BEST_CONFIG_PATH=${BEST_CONFIG_PATH:-do-exp-mixffn-autotune}
LOG_LEVEL=${LOG_LEVEL:-INFO}

declare -a USER_BEST_CONFIG_PATHS=()
if [ -n "$BEST_CONFIG_PATHS" ]; then
  read -r -a USER_BEST_CONFIG_PATHS <<< "$BEST_CONFIG_PATHS"
fi

declare -a BENCHMARK_CACHE_PATHS=("${USER_BEST_CONFIG_PATHS[@]}")

echo "Running do_exp layer benchmark"
echo "  providers=${PROVIDERS}"
echo "  attention_backends=${ATTENTION_BACKENDS}"
echo "  context_lens=${CONTEXT_LENS}"
echo "  stage=${STAGE}"
echo "  batch_sizes=${BATCH_SIZES}"
echo "  wsvd_rank_ratio=${WSVD_RANK_RATIO}"
echo "  ffn_rank_ratios=${FFN_RANK_RATIOS}"
echo "  ffn_svd_ratios=${FFN_SVD_RATIOS}"
echo "  bench_mode=${BENCH_MODE}"
echo "  layer_mode=${LAYER_MODE}"
echo "  stage_bench=${STAGE_BENCH}"
echo "  stage_bench_mode=${STAGE_BENCH_MODE}"
echo "  fake_fp16_correctness=${FAKE_FP16_CORRECTNESS}"
echo "  autotune_first=${AUTOTUNE_FIRST}"
echo "  best_config_path=${BEST_CONFIG_PATH}"
echo "  best_config_paths=${BEST_CONFIG_PATHS:-<none; online autotune>}"
echo "  output_dir=${OUTPUT_DIR}"
echo "  output_name=${OUTPUT_NAME}"

if [ "$AUTOTUNE_FIRST" = "1" ]; then
  IFS=',' read -r -a BATCH_SIZE_ARRAY <<< "$BATCH_SIZES"
  declare -a AUTOTUNE_SUCCESS_CACHE_PATHS=()
  for batch_size in "${BATCH_SIZE_ARRAY[@]}"; do
    batch_size=$(echo "$batch_size" | xargs)
    if [ -z "$batch_size" ]; then
      continue
    fi

    batch_cache_path="${BEST_CONFIG_PATH}-bsz${batch_size}"
    declare -a AUTOTUNE_BASE_CACHE_PATHS=("${USER_BEST_CONFIG_PATHS[@]}")
    AUTOTUNE_CMD=(
      python speed/kernel/layer_bench/do_exp/run_autotune.py
      --providers ${PROVIDERS}
      --batch-sizes "$batch_size"
      --query-len "$QUERY_LEN"
      --context-lens "$CONTEXT_LENS"
      --hidden-size "$HIDDEN_SIZE"
      --intermediate-size "$INTERMEDIATE_SIZE"
      --num-heads "$NUM_HEADS"
      --head-dim "$HEAD_DIM"
      --attention-rank-ratio "$ATTENTION_RANK_RATIO"
      --wsvd-rank-ratio "$WSVD_RANK_RATIO"
      --ffn-rank-ratios "$FFN_RANK_RATIOS"
      --ffn-svd-ratios "$FFN_SVD_RATIOS"
      --round-to "$ROUND_TO"
      --best-config-path "$BEST_CONFIG_PATH"
      --log-level "$LOG_LEVEL"
    )
    if [ ${#AUTOTUNE_BASE_CACHE_PATHS[@]} -gt 0 ]; then
      AUTOTUNE_CMD+=(--base-best-config-paths "${AUTOTUNE_BASE_CACHE_PATHS[@]}")
    fi

    echo "Autotuning batch_size=${batch_size} with cache=${batch_cache_path}"
    if "${AUTOTUNE_CMD[@]}"; then
      AUTOTUNE_SUCCESS_CACHE_PATHS+=("$batch_cache_path")
      echo "Autotune succeeded for batch_size=${batch_size}; saved cache=${batch_cache_path}"
    else
      echo "ERROR: autotune failed for batch_size=${batch_size}; skipping cache=${batch_cache_path}" >&2
    fi
  done
  BENCHMARK_CACHE_PATHS=("${USER_BEST_CONFIG_PATHS[@]}" "${AUTOTUNE_SUCCESS_CACHE_PATHS[@]}")
fi

COMMON_ARGS=(
  --providers ${PROVIDERS}
  --attention-backends ${ATTENTION_BACKENDS}
  --batch-sizes "$BATCH_SIZES"
  --query-len "$QUERY_LEN"
  --context-lens "$CONTEXT_LENS"
  --stage "$STAGE"
  --hidden-size "$HIDDEN_SIZE"
  --intermediate-size "$INTERMEDIATE_SIZE"
  --num-heads "$NUM_HEADS"
  --head-dim "$HEAD_DIM"
  --attention-rank-ratio "$ATTENTION_RANK_RATIO"
  --wsvd-rank-ratio "$WSVD_RANK_RATIO"
  --palu-group-size "$PALU_GROUP_SIZE"
  --palu-rank-k "$PALU_RANK_K"
  --palu-rank-v "$PALU_RANK_V"
  --ffn-rank-ratios "$FFN_RANK_RATIOS"
  --ffn-svd-ratios "$FFN_SVD_RATIOS"
  --round-to "$ROUND_TO"
  --repeat-time "$REPEAT_TIME"
  --bench-mode "$BENCH_MODE"
  --layer-mode "$LAYER_MODE"
  --stage-bench-mode "$STAGE_BENCH_MODE"
  --fake-fp16-atol "$FAKE_FP16_ATOL"
  --fake-fp16-rtol "$FAKE_FP16_RTOL"
  --output-dir "$OUTPUT_DIR"
  --output-name "$OUTPUT_NAME"
  --log-level "$LOG_LEVEL"
)

if [ "$STAGE_BENCH" = "1" ]; then
  COMMON_ARGS+=(--stage-bench)
fi

if [ "$FAKE_FP16_CORRECTNESS" = "1" ]; then
  COMMON_ARGS+=(--fake-fp16-correctness)
fi

if [ "$FAKE_FP16_FAIL_FAST" = "1" ]; then
  COMMON_ARGS+=(--fake-fp16-fail-fast)
fi

if [ ${#BENCHMARK_CACHE_PATHS[@]} -gt 0 ]; then
  COMMON_ARGS+=(--best-config-paths "${BENCHMARK_CACHE_PATHS[@]}")
fi

python speed/kernel/layer_bench/do_exp/run_bench.py "${COMMON_ARGS[@]}"
