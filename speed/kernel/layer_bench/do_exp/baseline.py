import torch
from torch.nn.attention import SDPBackend

from ffn_kernel.baseline_kernel import FP16LayerBaseline, PaluAttentionBlock
from ffn_kernel.utils import bench_ms, sdpa_backend_supported


def bench_fp16_eager(fp16_baseline: FP16LayerBaseline, x, k_cache, v_cache, repeat_time: int, bench_mode: str):
    attention = lambda: fp16_baseline.attention_only(x, k_cache, v_cache)
    attention_ms = bench_ms(attention, repeat_time=repeat_time, bench_mode=bench_mode)
    attn_input = attention()
    ffn_ms = bench_ms(lambda: fp16_baseline.ffn_only(attn_input), repeat_time=repeat_time, bench_mode=bench_mode)
    layer_ms = bench_ms(lambda: fp16_baseline(x, k_cache, v_cache), repeat_time=repeat_time, bench_mode=bench_mode)
    return attention_ms, ffn_ms, layer_ms, attn_input


def bench_fp16_flash(
    fp16_baseline: FP16LayerBaseline,
    x,
    k_cache,
    v_cache,
    repeat_time: int,
    bench_mode: str,
    q_len: int,
    kv_len: int,
    is_causal: bool,
):
    supported, reason = sdpa_backend_supported(SDPBackend.FLASH_ATTENTION, q_len=q_len, kv_len=kv_len, is_causal=is_causal)
    if not supported:
        return None, reason
    attention = lambda: fp16_baseline.attention_only_flash(x, k_cache, v_cache)
    attention_ms = bench_ms(attention, repeat_time=repeat_time, bench_mode=bench_mode)
    attn_input = attention()
    ffn_ms = bench_ms(lambda: fp16_baseline.ffn_only(attn_input), repeat_time=repeat_time, bench_mode=bench_mode)
    layer_ms = bench_ms(
        lambda: fp16_baseline.ffn_only(fp16_baseline.attention_only_flash(x, k_cache, v_cache)),
        repeat_time=repeat_time,
        bench_mode=bench_mode,
    )
    return (attention_ms, ffn_ms, layer_ms, attn_input), None


def bench_fp16_palu(
    palu_attention_block: PaluAttentionBlock,
    fp16_baseline: FP16LayerBaseline,
    x,
    k_cache,
    v_cache,
    repeat_time: int,
    bench_mode: str,
):
    attention = lambda: palu_attention_block.attention_only(x, k_cache, v_cache)
    attention_ms = bench_ms(attention, repeat_time=repeat_time, bench_mode=bench_mode)
    attn_input = attention()
    ffn_ms = bench_ms(lambda: fp16_baseline.ffn_only(attn_input), repeat_time=repeat_time, bench_mode=bench_mode)
    layer_ms = bench_ms(
        lambda: fp16_baseline.ffn_only(palu_attention_block.attention_only(x, k_cache, v_cache)),
        repeat_time=repeat_time,
        bench_mode=bench_mode,
    )
    return attention_ms, ffn_ms, layer_ms, attn_input


def make_fp16_cache(k_cache: torch.Tensor, v_cache: torch.Tensor):
    return k_cache.to(torch.float16), v_cache.to(torch.float16)
