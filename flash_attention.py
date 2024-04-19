import torch
import math as mt
import torch.nn as nn
from einops import rearrange
from torch.autograd.function import Function


class FlashAttentionFunction(Function):
    @staticmethod
    @torch.no_grad()
    def forward(
            ctx,
            q,
            k,
            v,
            mask,
            q_chunk_size,
            kv_chunk_size
    ):
        """Algorithm version 1"""
        device = q.device
        max_neg_value = -torch.finfo(q.dtype).max

        o = torch.zeros_like(q)
        l = torch.zeros((*q.shape[:-1], 1), device=device)
        m = torch.full((*q.shape[:-1], 1), max_neg_value, device=device)

        scale = (q.shape[-1] ** -0.5)

        num_row_titles = mt.ceil(q.shape[-2] / q_chunk_size)
        num_col_titles = mt.ceil(k.shape[-2] / kv_chunk_size)

        if mask is not None and mask.ndim == 2:
            mask = rearrange(mask, 'b n -> b 1 1 n')

        if mask is None:
            col_masks = (None,) * num_col_titles
            mask = (col_masks,) * num_row_titles
        else:
            mask = ((mask,) * num_row_titles) if mask.shape[-2] == 1 else mask.split(q_chunk_size, dim=-2)
            mask = tuple(
                ((row_mask,) * num_col_titles) if row_mask.shape[-1] == 1 else row_mask.split(kv_chunk_size, dim=-1) for
                row_mask in mask)

        row_splits = zip(
            q.split(q_chunk_size, dim=-2),
            o.split(q_chunk_size, dim=-2),
            mask,
            l.split(q_chunk_size, dim=-2),
            m.split(q_chunk_size, dim=-2)
        )

        for index, (qc, oc, row_mask, row_sums, row_maxes) in enumerate(row_splits):
            col_splits = zip(
                k.split(kv_chunk_size, dim=-2),
                v.split(kv_chunk_size, dim=-2),
                row_mask
            )

            for k_ind, (kc, vc, col_mask) in enumerate(col_splits):
                attn_weight = torch.einsum('... i d, ... j d -> ... i j', qc, kc) * scale

                if col_mask is not None:
                    attn_weight.masked_fill_(~col_mask, max_neg_value)

                block_rows_maxes = attn_weight.amax(dim=-1, keepdims=True)
                new_row_maxes = torch.maximum(block_rows_maxes, row_maxes)

                exp_weights = torch.exp(attn_weight - new_row_maxes)

                if col_mask is not None:
                    exp_weights.masked_fill_(~col_mask, 0.)

                block_rows_sums = exp_weights.sum(dim=-1, keepdims=True).clamp(min=1e-10)

                exp_values = torch.einsum('... i j, ... j d -> ... i d', exp_weights, vc)

                exp_row_max_diff = torch.exp(row_maxes - new_row_maxes)

                new_row_sums = exp_row_max_diff * row_sums + block_rows_sums

                oc.mul_(exp_row_max_diff).add_(exp_values)

                row_maxes.copy_(new_row_maxes)
                row_sums.copy_(new_row_sums)

            oc.div_(row_sums)
        lse = l.log() + m

        ctx.args = (scale, mask, q_chunk_size, kv_chunk_size)
        ctx.save_for_backward(q, k, v, o, lse)

        return o

    @staticmethod
    @torch.no_grad()
    def backward(ctx, do):
        scale, mask, q_chunk_size, kv_chunk_size = ctx.args
        q, k, v, o, lse = ctx.saved_tensors

        dq = torch.zeros_like(q)
        dk = torch.zeros_like(k)
        dv = torch.zeros_like(v)

        row_splits = zip(
            q.split(q_chunk_size, dim=-2),
            o.split(q_chunk_size, dim=-2),
            do.split(q_chunk_size, dim=-2),
            mask,
            lse.split(q_chunk_size, dim=-2),
            dq.split(q_chunk_size, dim=-2)
        )

        for index, (qc, oc, doc, row_mask, lsec, dqc) in enumerate(row_splits):
            col_splits = zip(
                k.split(kv_chunk_size, dim=-2),
                v.split(kv_chunk_size, dim=-2),
                dk.split(kv_chunk_size, dim=-2),
                dv.split(kv_chunk_size, dim=-2),
                row_mask
            )

            for k_ind, (kc, vc, dkc, dvc, col_mask) in enumerate(col_splits):
                attn_weights = torch.einsum('... i d, ... j d -> ... i j', qc, kc) * scale

                p = torch.exp(attn_weights - lsec)

                if col_mask is not None:
                    p.masked_fill_(~col_mask, 0.)

                dv_chunk = torch.einsum('... i j, ... i d -> ... j d', p.half(), doc)
                dp = torch.einsum('... i d, ... j d -> ... i j', doc, vc)

                D = (doc * oc).sum(dim=-1, keepdims=True)
                ds = p * scale * (dp - D)

                dq_chunk = torch.einsum('... i j, ... j d -> ... i d', ds.half(), kc)
                dk_chunk = torch.einsum('... i j, ... i d -> ... j d', ds.half(), qc)

                dqc.add_(dq_chunk)
                dkc.add_(dk_chunk)
                dvc.add_(dv_chunk)

        return dq, dk, dv, None, None, None, None


class FlashAttention(nn.Module):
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
        context = context if context else x

        if mask is not None:
            mask = mask.bool()

        q = self.linear_q(x)
        k, v = self.linear_kv(context).chunk(2, dim=-1)
        q, k, v = map(lambda x: rearrange(x, 'b n (h d) -> b h n d', h=self.args.num_heads), (q, k, v))

        outputs = FlashAttentionFunction.apply(q, k, v, mask, self.args.q_chunk_size, self.args.kv_chunk_size)

        outputs = rearrange(outputs, 'b h n d -> b n (h d)')

        outputs = self.linear_out(outputs)

        outputs = outputs + x

        return outputs
