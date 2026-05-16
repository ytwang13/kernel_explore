from pathlib import Path
from typing import Iterable

from ffn_kernel.utils import (
    ATTENTION_KERNELS,
    FFN_KERNELS,
    apply_cache_records,
    bench_ms,
    benchmark_stage_breakdown,
    clear_cache_records,
    resolve_best_config_paths_by_batch,
)


LAYER_KERNELS = {
    "__attention__": ATTENTION_KERNELS,
    **FFN_KERNELS,
}


def load_provider_caches(cache_paths: Iterable[Path], provider: str, kernels_map=LAYER_KERNELS) -> None:
    clear_cache_records(kernels_map)
    for cache_path in cache_paths:
        apply_cache_records(cache_path, kernels_map, provider_filter=provider)


def e2e_bench_ms(attention_fn, ffn_fn, repeat_time: int, bench_mode: str):
    return bench_ms(lambda: ffn_fn(attention_fn()), repeat_time=repeat_time, bench_mode=bench_mode)


def sum_bench_ms(attention_fn, ffn_fn, repeat_time: int, bench_mode: str):
    attention_ms, attention_p20_ms, attention_p80_ms = bench_ms(attention_fn, repeat_time=repeat_time, bench_mode=bench_mode)
    attention_out = attention_fn()
    ffn_ms, ffn_p20_ms, ffn_p80_ms = bench_ms(lambda: ffn_fn(attention_out), repeat_time=repeat_time, bench_mode=bench_mode)
    return (
        attention_ms + ffn_ms,
        attention_p20_ms + ffn_p20_ms,
        attention_p80_ms + ffn_p80_ms,
        attention_out,
        (attention_ms, attention_p20_ms, attention_p80_ms),
        (ffn_ms, ffn_p20_ms, ffn_p80_ms),
    )


def stage_bench(provider_attn_input, ffn_module, provider: str, repeat_time: int, stage_mode: str):
    return benchmark_stage_breakdown(
        provider_attn_input,
        ffn_module,
        provider,
        repeat_time=repeat_time,
        stage_mode=stage_mode,
    )


__all__ = [
    "e2e_bench_ms",
    "load_provider_caches",
    "resolve_best_config_paths_by_batch",
    "stage_bench",
    "sum_bench_ms",
]
