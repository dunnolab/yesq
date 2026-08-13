import math

import torch
import torch.nn as nn

import flash_attn

def get_alibi_slopes(n):
    def get_slopes_power_of_2(n):
        start = (2**(-2**-(math.log2(n)-3)))
        ratio = start
        return [start*ratio**i for i in range(n)]

    if math.log2(n).is_integer():
        return get_slopes_power_of_2(n)
    else:
        closest_power_of_2 = 2**math.floor(math.log2(n))
        return get_slopes_power_of_2(closest_power_of_2) + get_alibi_slopes(2*closest_power_of_2)[0::2][:n-closest_power_of_2]


# WARN: flash attention does not have cpu kernel implementation. You can use torch implementation on cpu, but remember
# that results from flash and torch will be different for the same input.
# example: https://github.com/Dao-AILab/flash-attention/issues/383
class FlashAliBiCausalSelfAttention(nn.Module):
    def __init__(self, hidden_dim, num_heads, dropout=0.0, normalize_qk=False):
        super().__init__()
        self.in_proj = nn.Linear(hidden_dim, hidden_dim * 3)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.register_buffer(
            "alibi_slopes", torch.as_tensor(get_alibi_slopes(num_heads)), persistent=False
        )
        if normalize_qk:
            self.q_norm = nn.LayerNorm(hidden_dim // num_heads)
            self.k_norm = nn.LayerNorm(hidden_dim // num_heads)

        self.dropout = dropout
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.normalize_qk = normalize_qk

    def forward(self, x):
        B, L, D = x.size()
        # (batch_size, seq_len, 3, num_heads, head_dim)
        qkv = self.in_proj(x).reshape(B, L, 3, self.num_heads, D // self.num_heads)

        # normalizing q,k, see: https://arxiv.org/abs/2302.05442
        if self.normalize_qk:
            q, k, v = qkv.unbind(2)
            q_norm, k_norm = self.q_norm(q), self.k_norm(k)
            qkv = torch.stack([q_norm, k_norm, v], dim=2).to(qkv.dtype)

        out = flash_attn.flash_attn_qkvpacked_func(
            qkv=qkv,
            dropout_p=self.dropout if self.training else 0.0,
            causal=True,
            alibi_slopes=self.alibi_slopes,
        )
        # (batch_size, seq_len, hidden_dim)
        out = self.out_proj(out.reshape(B, L, D))
        return out


class TransformerBlock(nn.Module):
    def __init__(
            self,
            hidden_dim: int,
            num_heads: int,
            attention_dropout: float,
            residual_dropout: float,
            normalize_qk: bool = False,
            pre_norm: bool = True,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.drop = nn.Dropout(residual_dropout)

        self.attention = FlashAliBiCausalSelfAttention(
            hidden_dim, num_heads, attention_dropout, normalize_qk=normalize_qk
        )
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, 4 * hidden_dim),
            nn.GELU(),
            nn.Linear(4 * hidden_dim, hidden_dim),
            nn.Dropout(residual_dropout),
        )
        self.pre_norm = pre_norm

    # [batch_size, seq_len, emb_dim] -> [batch_size, seq_len, emb_dim]
    def forward(self, x):
        if self.pre_norm:
            attention_out = self.attention(self.norm1(x))
            x = x + self.drop(attention_out)
            x = x + self.mlp(self.norm2(x))
        else:
            attention_out = self.attention(x)
            x = self.norm1(x + self.drop(attention_out))
            x = self.norm2(x + self.mlp(x))

        return x
