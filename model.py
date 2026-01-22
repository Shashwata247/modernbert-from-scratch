import torch.nn as nn
from embeddings import TokenEmbedding
from attention import MultiHeadSelfAttention
from ffn import GeGLU
from mlm import MLMHead


class EncoderLayer(nn.Module):
    def __init__(self, hidden_size, num_heads, ffn_mult = 4):
        super().__init__()
        self.ln1 = nn.LayerNorm(hidden_size)
        self.attn = MultiHeadSelfAttention(hidden_size, num_heads)
        self.ln2 = nn.LayerNorm(hidden_size)
        self.ffn = GeGLU(hidden_size, hidden_size * ffn_mult)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x

class ModernBert(nn.Module):
    def __init__(self, vocab_size, hidden_size, num_layers, num_heads):
        super().__init__()
        self.embedding = TokenEmbedding(vocab_size, hidden_size)
        self.layers = nn.ModuleList(
            [EncoderLayer(hidden_size, num_heads) for _ in range(num_layers)]
        )
        self.mlm = MLMHead(hidden_size, vocab_size)
        
    def forward(self, input_ids, labels = None):
        x = self.embedding(input_ids)
        for layer in self.layers:
            x = layer(x)

        return self.mlm(x, labels)