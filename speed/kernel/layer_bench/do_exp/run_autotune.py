import argparse
import logging
import pickle
import random
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import torch

LAYER_BENCH_DIR = Path(__file__).resolve().parents[1]
if str(LAYER_BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(LAYER_BENCH_DIR))

from benchmark_triton_int8_layer import make_latent_kv_cache, select_latent_attention_inputs
from ffn_kernel.baseline_kernel import Int8AttentionBlock
from ffn_kernel.utils import (
    ATTENTION_KERNELS,
    FFN_DATA_DIR,
    FFN_KERNELS,
    apply_cache_records,
    clear_cuda_state,
    get_kernel_record_name,
    parse_float_list,
    parse_int_list,
    resolve_best_config_paths,
    setup_logging,
)


LAYER_KERNELS = {
    "__attention__": ATTENTION_KERNELS,
    **FFN_KERNELS,
}
from do_exp.mixffn import (
    DEFAULT_PROVIDERS,
    FFN_NAME_MAP,
    make_ffn_module,
    normalize_providers,
    provider_needs_ffn_autotune,
    provider_settings,
)


LOGGER = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="Autotune ref_w8a8 and mixffn kernels used by the layer benchmark.")
    parser.add_argument("--providers", nargs="+", default=DEFAULT_PROVIDERS, choices=sorted(FFN_NAME_MAP))
    parser.add_argument("--batch-sizes", type=parse_int_list, default=[1, 16, 32, 64])
    parser.add_argument("--query-len", type=int, default=1)
    parser.add_argument("--context-lens", type=parse_int_list, default=[1, 256, 1024, 8192])
    parser.add_argument("--hidden-size", type=int, default=4096)
    parser.add_argument("--intermediate-size", type=int, default=14336)
    parser.add_argument("--num-heads", type=int, default=32)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--attention-rank-ratio", type=float, default=0.5)
    parser.add_argument("--wsvd-rank-ratio", type=float, default=None)
    parser.add_argument("--ffn-rank-ratios", type=parse_float_list, default=[0.5, 0.7, 0.9])
    parser.add_argument("--ffn-svd-ratios", type=parse_float_list, default=[0.1, 0.5, 0.9])
    parser.add_argument("--round-to", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--best-config-path", type=str, default="mixffn-autotune")
    parser.add_argument("--base-best-config-paths", nargs="*", default=[])
    parser.add_argument("--log-level", type=str, default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser.parse_args()


def init_record_files(best_config_path: str, args_dict: Dict) -> tuple[Path, Path, Dict]:
    FFN_DATA_DIR.mkdir(parents=True, exist_ok=True)
    yaml_path = FFN_DATA_DIR / f"{best_config_path}.yaml"
    pkl_path = FFN_DATA_DIR / f"{best_config_path}.pkl"
    yaml_path.write_text("", encoding="utf-8")
    records = {"args": args_dict}
    with pkl_path.open("wb") as f:
        pickle.dump(records, f)
    return yaml_path, pkl_path, records


def append_yaml_result(yaml_path: Path, batch_size: int, context_len: int, provider: str, rank_ratio: float, svd_ratio: float, best_configs: Dict) -> None:
    import yaml

    current = {}
    if yaml_path.exists() and yaml_path.read_text(encoding="utf-8").strip():
        current = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    batch_key = f"batch-{batch_size}"
    context_key = f"context-{context_len}"
    rank_key = f"rank-{rank_ratio:.3f}"
    svd_key = f"svd-{svd_ratio:.3f}"
    current.setdefault(batch_key, {}).setdefault(context_key, {}).setdefault(rank_key, {}).setdefault(svd_key, {})[provider] = best_configs
    with yaml_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(current, f, sort_keys=False)


def append_pickle_result(pkl_path: Path, records: Dict, batch_size: int, context_len: int, provider: str, rank_ratio: float, svd_ratio: float, kernels) -> None:
    batch_key = f"batch-{batch_size}"
    context_key = f"context-{context_len}"
    rank_key = f"rank-{rank_ratio:.3f}"
    svd_key = f"svd-{svd_ratio:.3f}"
    records.setdefault(batch_key, {}).setdefault(context_key, {}).setdefault(rank_key, {}).setdefault(svd_key, {}).setdefault(provider, {})
    for kernel in kernels:
        if not hasattr(kernel, "best_config"):
            continue
        record_name = get_kernel_record_name(kernel, provider)
        record = {
            "cache": kernel.cache,
            "keys": kernel.keys,
            "best_config": kernel.best_config.all_kwargs(),
        }
        records[batch_key][context_key][rank_key][svd_key][provider][record_name] = record
        records[record_name] = record
    with pkl_path.open("wb") as f:
        pickle.dump(records, f)


def main():
    args = parse_args()
    setup_logging(args.log_level)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for autotune.")
    if args.hidden_size != args.num_heads * args.head_dim:
        raise ValueError("--hidden-size must equal --num-heads * --head-dim")

    providers = normalize_providers(args.providers)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    for best_config_path in resolve_best_config_paths(args.base_best_config_paths):
        apply_cache_records(best_config_path, LAYER_KERNELS)

    wsvd_rank_ratio = args.attention_rank_ratio if args.wsvd_rank_ratio is None else args.wsvd_rank_ratio
    attention_block = Int8AttentionBlock(args.hidden_size, args.num_heads, args.head_dim, args.attention_rank_ratio, device="cuda").eval()
    ref_attention_block = Int8AttentionBlock(args.hidden_size, args.num_heads, args.head_dim, wsvd_rank_ratio, device="cuda").eval()

    generator = torch.Generator(device="cuda")
    generator.manual_seed(args.seed)

    with torch.inference_mode():
        for batch_size in args.batch_sizes:
            batch_best_config_path = f"{args.best_config_path}-bsz{batch_size}"
            yaml_path, pkl_path, records = init_record_files(batch_best_config_path, vars(args) | {"providers": providers})
            LOGGER.info("Starting autotune batch=%d cache_prefix=%s", batch_size, batch_best_config_path)

            for context_len in args.context_lens:
                if args.query_len != 1 or context_len <= 0:
                    LOGGER.warning("Skipping context=%d because latent int8 attention requires decode query_len=1 and context_len>0.", context_len)
                    continue
                x = torch.randn((batch_size, args.query_len, args.hidden_size), device="cuda", dtype=torch.float16, generator=generator).contiguous()
                attention_inputs = {
                    "default": make_latent_kv_cache(batch_size, args.num_heads, context_len, args.head_dim, args.attention_rank_ratio, "cuda", generator)
                }
                attention_inputs["ref"] = attention_inputs["default"] if wsvd_rank_ratio == args.attention_rank_ratio else make_latent_kv_cache(
                    batch_size, args.num_heads, context_len, args.head_dim, wsvd_rank_ratio, "cuda", generator
                )

                for provider in providers:
                    provider_attention_block = ref_attention_block if provider == "ref_w8a8" else attention_block
                    attn_args = select_latent_attention_inputs(provider, attention_inputs)
                    attn_input = provider_attention_block(x, *attn_args)
                    for rank_ratio, svd_ratio in provider_settings(provider, args.ffn_rank_ratios, args.ffn_svd_ratios):
                        effective_rank_ratio = 0.5 if rank_ratio is None else rank_ratio
                        effective_svd_ratio = 0.5 if svd_ratio is None else svd_ratio
                        LOGGER.info(
                            "Autotuning provider=%s batch=%d context=%d rank_ratio=%.2f svd_ratio=%.2f",
                            provider,
                            batch_size,
                            context_len,
                            effective_rank_ratio,
                            effective_svd_ratio,
                        )
                        if provider_needs_ffn_autotune(provider):
                            ffn_module = make_ffn_module(args, batch_size, effective_rank_ratio, effective_svd_ratio)
                            _ = FFN_NAME_MAP[provider](attn_input, ffn_module)
                        kernels = ATTENTION_KERNELS + FFN_KERNELS[provider]
                        best_configs = {
                            get_kernel_record_name(kernel, provider): kernel.best_config.all_kwargs()
                            for kernel in kernels
                            if hasattr(kernel, "best_config")
                        }
                        append_yaml_result(yaml_path, batch_size, context_len, provider, effective_rank_ratio, effective_svd_ratio, best_configs)
                        append_pickle_result(pkl_path, records, batch_size, context_len, provider, effective_rank_ratio, effective_svd_ratio, kernels)
                    del attn_input
                del x
                del attention_inputs
                clear_cuda_state()


if __name__ == "__main__":
    main()
