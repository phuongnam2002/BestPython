import torch
import torch.nn as nn
from einops import rearrange
from functools import partial
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def attention(
        q, k, v,
        mask=None,
):
    scale = q.shape[-1] ** -0.5

    q = q * scale

    sim = torch.einsum('b h i d, b h j d -> b h i j', q, k)

    mask_value = torch.finfo(sim.dtype).max

    if mask is not None:
        if mask.ndim == 2:
            mask = rearrange(mask, 'b j -> b 1 1 j')

        sim = sim.masked_fill(~mask, mask_value)

    sim = sim - sim.max(dim=-1, keepdim=True).detach()

    attn = sim.softmax(dim=-1)

    out = torch.einsum('b h i j, b h j d -> b h i d', attn, v)

    return out


def summarize_qkv_chunk(
        q, k, v,
        dropout,
        mask=None
):
    weight = torch.einsum('b h i d, b h j d -> b h i j', q, k)

    mask_value = -torch.finfo(weight.dtype).max

    if mask is not None:
        mask = rearrange(mask, 'b j -> b 1 1 j')
        weight = weight.masked_fill(~mask, mask_value)

    weight_max = weight.amax(dim=-1, keepdim=True).detach()
    weight = weight - weight_max

    exp_weight = weight.exp()

    exp_weight = F.dropout(exp_weight, p=dropout)

    weight_value = torch.einsum('b h i j, b h j d -> b h i d', exp_weight, v)

    exp_weight = exp_weight.sum(dim=-1)
    weight_max = rearrange(weight_max, '.. 1 -> ...')

    return exp_weight, weight_value, weight_max


checkpointed_summarize_qkv_chunk = partial(checkpoint, summarize_qkv_chunk)


def memory_efficient_attention(
        q, k, v,
        args,
        mask=None,
):
    scale = q.shape[-1] ** -0.5
    q = q * scale

    needs_backwards = q.requires_grad or k.requires_grad or v.requires_grad
    summarize_qkv_fn = checkpointed_summarize_qkv_chunk if needs_backwards else summarize_qkv_chunk

    q_chunks = q.split(args.q_chunk_size, dim=-2)
    k_chunks = k.split(args.kv_chunk_size, dim=-2)
    v_chunks = v.split(args.kv_chunk_size, dim=-2)
    mask_chunks = mask.split(args.kv_chunk_size, dim=-1) if mask is not None else ((None,) * len(k_chunks))

    out = []

    for q_index, q_chunk in enumerate(q_chunks):
        exp_weights = []
        weight_maxes = []
        weighted_values = []

        for k_index, (k_chunk, v_chunk, mask_chunk) in enumerate(zip(k_chunks, v_chunks, mask_chunks)):
            q_start_index = q_index * args.q_chunk_size
            k_start_index = k_index * args.kv_chunk_size

            exp_weight_chunk, weighted_value_chunk, weight_max_chunk = summarize_qkv_fn(
                q_chunk, k_chunk, v_chunk,
                mask_chunk,
                (q_start_index, k_start_index),
                args.dropout if args.do_train else 0.
            )

            exp_weights.append(exp_weight_chunk)
            weighted_values.append(weighted_value_chunk)
            weight_maxes.append(weight_max_chunk)

        weight_maxes = torch.stack(weight_maxes, dim=-1)

        weighted_values = torch.stack(weighted_values, dim=-1)
        exp_weights = torch.stack(exp_weights, dim=-1)

        global_max = weight_maxes.amax(dim=-1, keepdim=True)
        renorm_factor = (weight_maxes - global_max).exp().detach()

        exp_weights = exp_weights * renorm_factor
        weighted_values = weighted_values * rearrange(renorm_factor, '... c -> ... 1 c')

        all_values = weighted_values.sum(dim=-1)

        all_weights = exp_weights.sum(dim=-1)

        normalized_values = all_values / (rearrange(all_weights, '... -> ... 1'))
        out.append(normalized_values)

    out = torch.cat(out, dim=-2)

    return out


class MEAttention(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args

        inner_dim = args.num_heads * args.hidden_size_head

        self.linear_q = nn.Linear(args.hidden_size, inner_dim, bias=False)
        self.linear_kv = nn.Linear(args.hidden_size, inner_dim * 2, bias=False)
        self.linear_out = nn.Linear(inner_dim, args.hidden_size, bias=False)

    def forward(
            self,
            x,
            context=None,
            mask=None,
    ):
        context = context if context is not None else x

        q = self.linear_q(x)
        k, v = self.linear_kv(context).chunk(2, dim=-1)

        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.args.num_heads), (q, k, v))

        out = memory_efficient_attention(
            q, k, v,
            mask=mask,
            args=self.args,
        )

        out = rearrange(out, 'b h n d -> b n (h d)')

        out = self.linear_out(out)

        return out
