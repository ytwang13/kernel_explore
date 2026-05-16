import math
import sys
from pathlib import Path
from typing import List

import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

SPEED_DIR = Path(__file__).resolve().parents[3]
FD_KERNEL_DIR = SPEED_DIR / "kernel" / "layer_bench" / "fd_kernel"
if str(SPEED_DIR) not in sys.path:
    sys.path.insert(0, str(SPEED_DIR))
if str(FD_KERNEL_DIR) not in sys.path:
    sys.path.insert(0, str(FD_KERNEL_DIR))

from flash_decoding import token_decode_attention_flash_int8_latent_per_head_decoding_rope

from . import mix_ffn_kernel
from .utils import _rms_norm


BASELINE_FFN_NAME_MAP = {
    "ref_w8a8": mix_ffn_kernel.NAME["ref_w8a8"],
}
BASELINE_FFN_KERNELS = {
    "ref_w8a8": (),
}


class MockInferState:
    def __init__(self, batch_size: int, max_len_in_batch: int, seq_lens: List[int]):
        self.batch_size = batch_size
        self.max_len_in_batch = max_len_in_batch
        self.b_seq_len = torch.tensor(seq_lens, dtype=torch.int32, device="cuda")
        self.b_req_idx = torch.arange(batch_size, dtype=torch.int32, device="cuda")

        class ReqManager:
            def __init__(self, bsz: int, max_len: int):
                self.req_to_token_indexs = torch.arange(bsz * max_len, dtype=torch.int32, device="cuda").view(bsz, max_len)

        self.req_manager = ReqManager(batch_size, max_len_in_batch)


class Int8AttentionBlock(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        head_dim: int,
        rank_ratio: float,
        device: str,
        dtype: torch.dtype = torch.float16,
    ):
        super().__init__()
        if hidden_size != num_heads * head_dim:
            raise ValueError("hidden_size must equal num_heads * head_dim")

        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.rank_head = max(1, int(rank_ratio * head_dim))

        self.down_proj_q = nn.Linear(hidden_size, num_heads * self.rank_head, bias=False, device=device, dtype=dtype)
        self.up_proj_q = nn.Parameter(torch.empty(self.rank_head, hidden_size, device=device, dtype=dtype))
        self.up_proj_k = nn.Parameter(torch.empty(self.rank_head, hidden_size, device=device, dtype=dtype))
        self.up_proj_v = nn.Parameter(torch.empty(self.rank_head, hidden_size, device=device, dtype=dtype))
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False, device=device, dtype=dtype)
        self.input_layernorm_weight = nn.Parameter(torch.ones(hidden_size, device=device, dtype=dtype))

        torch.nn.init.xavier_uniform_(self.down_proj_q.weight)
        torch.nn.init.xavier_uniform_(self.up_proj_q)
        torch.nn.init.xavier_uniform_(self.up_proj_k)
        torch.nn.init.xavier_uniform_(self.up_proj_v)
        torch.nn.init.xavier_uniform_(self.o_proj.weight)

        wuk_q, wuk_scale = self._quantize_wuk(self.up_proj_k.detach())
        self.register_buffer("wuk_q", wuk_q, persistent=False)
        self.register_buffer("wuk_scale", wuk_scale, persistent=False)
        self.register_buffer("wuvout", self._compose_wuvout().detach(), persistent=False)

    def _compose_wuvout(self) -> torch.Tensor:
        wuv = self.up_proj_v.view(self.num_heads, self.rank_head, self.head_dim)
        wout = self.o_proj.weight.t().contiguous().view(self.num_heads, self.head_dim, self.hidden_size)
        return (wuv @ wout).reshape(self.num_heads * self.rank_head, self.hidden_size).contiguous()

    def _quantize_wuk(self, wuk: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        scale = wuk.abs().amax(dim=0, keepdim=True) / 128
        scale = scale.clamp_min(1e-4).to(torch.float16)
        wuk_q = torch.clamp(torch.round(wuk / scale), -128, 127).to(torch.int8)
        return wuk_q.contiguous(), scale.contiguous()

    def forward(
        self,
        x: torch.Tensor,
        cache_latent_k: torch.Tensor,
        cache_latent_k_scale: torch.Tensor,
        cache_latent_v: torch.Tensor,
        cache_latent_v_scale: torch.Tensor,
        infer_state: MockInferState,
    ) -> torch.Tensor:
        bsz, q_len, _ = x.shape
        if q_len != 1:
            raise ValueError(f"Int8 latent attention only supports decode query_len=1, got {q_len}")
        x = _rms_norm(x, self.input_layernorm_weight)
        residual = x

        latent_q = self.down_proj_q(x).view(bsz, q_len, self.num_heads, self.rank_head)
        wuq = self.up_proj_q.view(self.num_heads, self.rank_head, self.head_dim)
        q = (latent_q.transpose(1, 2) @ wuq).transpose(1, 2).contiguous()
        q = q.view(bsz * q_len, self.num_heads, self.head_dim)

        attn_output = token_decode_attention_flash_int8_latent_per_head_decoding_rope(
            q,
            infer_state,
            self.num_heads,
            self.head_dim,
            cache_latent_k,
            cache_latent_k_scale,
            cache_latent_v,
            cache_latent_v_scale,
            self.wuk_q,
            self.wuk_scale,
        )
        attn_output = attn_output.view(bsz, q_len, self.num_heads * self.rank_head)
        return attn_output @ self.wuvout + residual


class FP16LayerBaseline(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_heads: int,
        head_dim: int,
        device: str,
        dtype: torch.dtype = torch.float16,
    ):
        super().__init__()
        if hidden_size != num_heads * head_dim:
            raise ValueError("hidden_size must equal num_heads * head_dim")

        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_heads = num_heads
        self.head_dim = head_dim

        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False, device=device, dtype=dtype)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False, device=device, dtype=dtype)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False, device=device, dtype=dtype)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False, device=device, dtype=dtype)

        self.ffn_up_proj = nn.Linear(hidden_size, intermediate_size, bias=False, device=device, dtype=dtype)
        self.ffn_gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False, device=device, dtype=dtype)
        self.ffn_down_proj = nn.Linear(intermediate_size, hidden_size, bias=False, device=device, dtype=dtype)
        self.input_layernorm_weight = nn.Parameter(torch.ones(hidden_size, device=device, dtype=dtype))
        self.post_attention_layernorm_weight = nn.Parameter(torch.ones(hidden_size, device=device, dtype=dtype))

    def _project_attention_inputs(
        self,
        x: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz = x.shape[0]
        x = _rms_norm(x, self.input_layernorm_weight)
        residual = x

        q = self.q_proj(x).view(bsz, -1, self.num_heads, self.head_dim).transpose(1, 2).contiguous()
        k = self.k_proj(x).view(bsz, -1, self.num_heads, self.head_dim).transpose(1, 2).contiguous()
        v = self.v_proj(x).view(bsz, -1, self.num_heads, self.head_dim).transpose(1, 2).contiguous()

        k_cache = torch.cat([k_cache, k], dim=2)
        v_cache = torch.cat([v_cache, v], dim=2)
        return q, k_cache, v_cache, residual

    def attention_only_with_backend(
        self,
        x: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        backend: SDPBackend,
    ) -> torch.Tensor:
        q, k_cache, v_cache, residual = self._project_attention_inputs(x, k_cache, v_cache)
        bsz = x.shape[0]
        with sdpa_kernel(backend):
            attn_output = F.scaled_dot_product_attention(q, k_cache, v_cache, attn_mask=None, is_causal=True)
        attn_output = attn_output.reshape(bsz, -1, self.hidden_size)
        return self.o_proj(attn_output) + residual

    def attention_only(
        self,
        x: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
    ) -> torch.Tensor:
        return self.attention_only_with_backend(x, k_cache, v_cache, SDPBackend.MATH)

    def attention_only_flash(
        self,
        x: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
    ) -> torch.Tensor:
        q, k_cache, v_cache, residual = self._project_attention_inputs(x, k_cache, v_cache)
        bsz = x.shape[0]
        attn_output = F.scaled_dot_product_attention(q, k_cache, v_cache, attn_mask=None, is_causal=True)
        attn_output = attn_output.reshape(bsz, -1, self.hidden_size)
        return self.o_proj(attn_output) + residual

    def ffn_only(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = _rms_norm(x, self.post_attention_layernorm_weight)
        ffn_up = self.ffn_up_proj(x)
        ffn_gate = self.ffn_gate_proj(x)
        mid = ffn_up * F.silu(ffn_gate)
        return self.ffn_down_proj(mid) + residual

    def forward(
        self,
        x: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
    ) -> torch.Tensor:
        return self.ffn_only(self.attention_only(x, k_cache, v_cache))


class HeadwiseLowRankModule(nn.Module):
    def __init__(
        self,
        ranks: List[int],
        in_features: int,
        out_features: int,
        device: str,
        dtype: torch.dtype = torch.float16,
    ):
        super().__init__()
        self.ranks = ranks
        self.num_groups = len(ranks)
        self.in_features = in_features
        self.out_features = out_features
        self.group_dim = out_features // self.num_groups
        if self.group_dim * self.num_groups != self.out_features:
            raise ValueError("out_features must be divisible by num_groups")

        self.VT = nn.Linear(in_features, sum(ranks), bias=False, device=device, dtype=dtype)
        self.U_list = nn.ModuleList(
            [
                nn.Linear(rank, self.group_dim, bias=False, device=device, dtype=dtype)
                for rank in ranks
            ]
        )

    def project_to_latent(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.VT(hidden_states)

    def build_headwise_basis(self, group_size: int, head_dim: int) -> torch.Tensor:
        basis = []
        for linear in self.U_list:
            group_weight = linear.weight.view(group_size, head_dim, -1).permute(0, 2, 1).contiguous()
            basis.append(group_weight)
        return torch.cat(basis, dim=0).contiguous()


class PaluAttentionBlock(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        head_dim: int,
        group_size: int,
        total_rank_k: int,
        total_rank_v: int,
        device: str,
        dtype: torch.dtype = torch.float16,
    ):
        super().__init__()
        if hidden_size != num_heads * head_dim:
            raise ValueError("hidden_size must equal num_heads * head_dim")
        if num_heads % group_size != 0:
            raise ValueError("num_heads must be divisible by group_size")

        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.group_size = group_size
        self.num_groups = num_heads // group_size
        if total_rank_k % self.num_groups != 0 or total_rank_v % self.num_groups != 0:
            raise ValueError("PALU total ranks must be divisible by num_groups")
        self.group_rank_k = total_rank_k // self.num_groups
        self.group_rank_v = total_rank_v // self.num_groups

        rank_k_list = [self.group_rank_k for _ in range(self.num_groups)]
        rank_v_list = [self.group_rank_v for _ in range(self.num_groups)]
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False, device=device, dtype=dtype)
        self.k_proj = HeadwiseLowRankModule(rank_k_list, hidden_size, hidden_size, device=device, dtype=dtype)
        self.v_proj = HeadwiseLowRankModule(rank_v_list, hidden_size, hidden_size, device=device, dtype=dtype)
        self.o_proj = nn.Linear(
            self.group_rank_v * self.num_heads,
            hidden_size,
            bias=False,
            device=device,
            dtype=dtype,
        )
        self.input_layernorm_weight = nn.Parameter(torch.ones(hidden_size, device=device, dtype=dtype))

    def _causal_mask(self, q_len: int, kv_len: int, context_len: int, device: torch.device) -> torch.Tensor:
        q_positions = context_len + torch.arange(q_len, device=device)
        kv_positions = torch.arange(kv_len, device=device)
        return kv_positions.unsqueeze(0) > q_positions.unsqueeze(1)

    def attention_only(
        self,
        x: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
    ) -> torch.Tensor:
        bsz, q_len, _ = x.shape
        x = _rms_norm(x, self.input_layernorm_weight)
        residual = x
        context_len = k_cache.shape[2]

        q = self.q_proj(x).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2).contiguous()
        k_latent = self.k_proj.project_to_latent(x).view(bsz, q_len, self.num_groups, self.group_rank_k).transpose(1, 2).contiguous()
        v_latent = self.v_proj.project_to_latent(x).view(bsz, q_len, self.num_groups, self.group_rank_v).transpose(1, 2).contiguous()

        key_latent = torch.cat([k_cache, k_latent], dim=2).contiguous()
        value_latent = torch.cat([v_cache, v_latent], dim=2).contiguous()
        kv_len = key_latent.shape[2]

        headwise_basis = self.k_proj.build_headwise_basis(self.group_size, self.head_dim)
        low_rank_query = torch.einsum("bhqd,hrd->bhqr", q, headwise_basis)
        key_latent_per_head = key_latent.repeat_interleave(self.group_size, dim=1)
        attn_scores = torch.einsum("bhqr,bhsr->bhqs", low_rank_query, key_latent_per_head)
        attn_scores = attn_scores / math.sqrt(self.head_dim)

        causal_mask = self._causal_mask(q_len, kv_len, context_len, x.device)
        attn_scores = attn_scores.masked_fill(causal_mask.view(1, 1, q_len, kv_len), float("-inf"))
        attn_probs = torch.softmax(attn_scores, dim=-1, dtype=torch.float32).to(q.dtype)

        value_latent_per_head = value_latent.repeat_interleave(self.group_size, dim=1)
        attn_output = torch.einsum("bhqs,bhsr->bhqr", attn_probs, value_latent_per_head)
        attn_output = attn_output.transpose(1, 2).contiguous().reshape(bsz, q_len, -1)
        return self.o_proj(attn_output) + residual
