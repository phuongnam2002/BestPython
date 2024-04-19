import torch
import torch.nn as nn
from einops import rearrange
from functools import partial
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class AttentionBLock(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args

    def split_heads(self, x):
        return x.view(x.size(0), x.size(1), self.args.num_heads, -1)

    def merge_heads(self, x):
        return x.view(x.size(0), x.size(1), -1)

    def summarize_qkv_chunk(
            self,
            q, k, v,
            mask=None,
    ):
        weight = torch.einsum('b h i d, b h j d -> b h i j', q, k)

        if mask is not None:
            mask = rearrange(mask, 'b j -> b 1 1 j').bool()
            weight = weight.masked_fill(~mask, 0.0)

        weight_max = weight.amax(dim=-1, keepdim=True).detach()
        weight = weight - weight_max

        exp_weight = weight.exp()
        exp_weight = F.dropout(exp_weight, p=self.args.dropout_rate)

        weighted_value = torch.einsum('b h i j, b h j d -> b h i d', exp_weight, v)

        exp_weight = exp_weight.sum(dim=-1)
        weight_max = rearrange(weight_max, '... 1 -> ...')

        return exp_weight, weighted_value, weight_max

    def memory_efficient_attention(
            self,
            q, k, v,
            mask=None,
    ):
        checkpointed_summarize_qkv_chunk = partial(checkpoint, self.summarize_qkv_chunk)
        needs_backwards = q.requires_grad or k.requires_grad or v.requires_grad
        summarize_qkv_fn = checkpointed_summarize_qkv_chunk if needs_backwards else self.summarize_qkv_chunk

        q_chunks = q.split(self.args.q_chunk_size, dim=-2)
        k_chunks = k.split(self.args.kv_chunk_size, dim=-2)
        v_chunks = v.split(self.args.kv_chunk_size, dim=-2)

        if mask is not None:
            mask_chunks = mask.split(self.args.kv_chunk_size, dim=-1)
        else:
            mask_chunks = ((None,)) * len(k_chunks)

        out = []

        for q_index, q_chunk in enumerate(q_chunks):
            exp_weights = []
            weight_maxes = []
            weighted_values = []

            for k_index, (k_chunk, v_chunk, mask_chunk) in enumerate(zip(k_chunks, v_chunks, mask_chunks)):
                exp_weight_chunk, weighted_value_chunk, weight_max_chunk = summarize_qkv_fn(
                    q_chunk, k_chunk, v_chunk,
                    mask_chunk,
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


class BlockwiseParallelAttention(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.attention = AttentionBLock(args)

        self.linear = nn.Linear(self.args.hidden_size, self.args.hidden_size)

    def forward(self, x, attention_mask=None):
        query = self.attention.split_heads(x)
        key = self.attention.split_heads(x)
        value = self.attention.split_heads(x)

        batch_size, seq_len, _, _ = query.shape

        query = query.transpose(1, 2).reshape(batch_size * self.args.num_heads, seq_len, -1)
        key = key.permute(0, 2, 3, 1).reshape(batch_size * self.args.num_heads, -1, seq_len)
        value = value.transpose(1, 2).reshape(batch_size * self.args.num_heads, seq_len, -1)

        reshaped_query = query.reshape(
            batch_size, self.args.num_heads, query.shape[1], query.shape[2]
        ).permute(0, 2, 1, 3)  # batch_size, seq_len, num_heads, dim

        reshaped_key = key.reshape(
            batch_size, self.args.num_heads, key.shape[1], key.shape[2]
        ).permute(0, 3, 1, 2)  # batch_size, dim, seq_len, num_heads

        reshaped_value = value.reshape(
            batch_size, self.args.num_heads, value.shape[1], value.shape[2]
        ).permute(0, 2, 1, 3)  # batch_size, seq_len, num_heads, dim

        attention_mea_outputs = self.attention.memory_efficient_attention(
            reshaped_query, reshaped_key, reshaped_value, attention_mask
        )

        attention_mea_outputs = self.attention.merge_heads(attention_mea_outputs)

        outputs = self.linear(attention_mea_outputs)

        outputs = outputs + attention_mea_outputs + x

        return outputs
