from typing import Iterable, List

from ffn_kernel.utils import (
    DEFAULT_PROVIDERS,
    FFN_KERNELS,
    FFN_NAME_MAP,
    bench_ms,
    build_module_bank,
    get_effective_ffn_shapes,
    make_ffn_module,
)


def normalize_providers(providers: Iterable[str]) -> List[str]:
    providers = list(providers)
    invalid = [provider for provider in providers if provider not in FFN_NAME_MAP]
    if invalid:
        raise ValueError(f"Unknown providers: {invalid}. Valid providers are {sorted(FFN_NAME_MAP)}.")
    return providers


def provider_settings(provider: str, rank_ratios: List[float], svd_ratios: List[float]) -> List[tuple[float | None, float | None]]:
    if provider == "ref_w8a8":
        return [(None, None)]
    if provider == "mixffn":
        return [(rank_ratio, svd_ratio) for rank_ratio in rank_ratios for svd_ratio in svd_ratios]
    raise ValueError(f"Unsupported provider: {provider}")


def provider_needs_ffn_autotune(provider: str) -> bool:
    return bool(FFN_KERNELS[provider])


def bench_mixffn(provider: str, attn_input, ffn_module, repeat_time: int, bench_mode: str):
    return bench_ms(
        lambda: FFN_NAME_MAP[provider](attn_input, ffn_module),
        repeat_time=repeat_time,
        bench_mode=bench_mode,
    )


__all__ = [
    "DEFAULT_PROVIDERS",
    "FFN_KERNELS",
    "FFN_NAME_MAP",
    "bench_mixffn",
    "build_module_bank",
    "get_effective_ffn_shapes",
    "make_ffn_module",
    "normalize_providers",
    "provider_needs_ffn_autotune",
    "provider_settings",
]
