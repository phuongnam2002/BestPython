import torch
import torch.nn as nn
from einops import rearrange


def rotate_half(x):
    x = rearrange(x, '... (d r) -> ... d r', r=2)
    x1, x2 = torch.unbind(x, dim=-1)
    x = torch.stack((-x2, x1), dim=-1)

    x = rearrange(x, '... d r -> ... (d r)')

    return x


def apply_rotary_embedding(x, t, start_index=0, seq_dim=-2):
    if t.ndim == 3:
        seq_len = t.shape[seq_dim]
        x = x[-seq_len:].to(t)

    rot_dim = x.shape[-1]
    end_index = start_index + rot_dim

    t_left, t, t_right = t[..., :start_index], t[..., start_index:end_index], t[..., end_index:]
    t = (t * x.cos()) + (rotate_half(t) * x.sin())

    return torch.cat((t_left, t, t_right), dim=-1)


class RoPE(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args

        self.theta = 10000 * 1.0 ** (args.hidden_size / (args.hidden_size - 2))

        self.angles = 1. / (self.theta ** (
                2 * torch.arange(args.hidden_size).float() / args.hidden_size))

        self.angles = nn.Parameter(self.angles, requires_grad=True)

    def forward(self, x):
        return apply_rotary_embedding(self.angles, x)
