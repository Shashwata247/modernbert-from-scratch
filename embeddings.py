import torch
import torch.nn as nn

class TokenEmbedding(nn.Module):
    def __init__(self, vocab_size, hidden_size): 
        # vocab_size: number of tokens
        # hidden_size: size of each token vector
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_size)

    def forward(self, input_ids):
        return self.embedding(input_ids)