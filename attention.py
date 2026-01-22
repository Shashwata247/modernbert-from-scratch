import torch
import torch.nn as nn
import math

class MultiHeadSelfAttention(nn.Module):
    def __init__(self, hidden_size, num_heads):
        super().__init__()
        assert hidden_size % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = hidden_size//num_heads

        self.qkv = nn.Linear(hidden_size, 3 * hidden_size, bias = False)
        self.out = nn.Linear(hidden_size, hidden_size, bias = False)

    def forward(self, x):
        B, T, H = x.shape

        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim = -1)

        q = q.view(B, T, self.num_heads, self.head_dim).transpose(1,2)
        k = k.view(B, T, self.num_heads, self.head_dim).transpose(1,2)
        v = v.view(B, T, self.num_heads, self.head_dim).transpose(1,2)

        scores = (q @ k.transpose(-2,-1)) / math.sqrt(self.head_dim)
        attn = scores.softmax(dim = -1)

        out = attn @ v
        out = out.transpose(1,2).contiguous().view(B, T, H)

        return self.out(out)