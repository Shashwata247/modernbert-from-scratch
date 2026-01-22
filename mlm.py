import torch
import torch.nn as nn

class MLMHead(nn.Module):
    def __init__(self, hidden_size, vocab_size):
        super().__init__()
        self.proj = nn.Linear(hidden_size, vocab_size, bias = False)

    
    def forward(self, x, labels = None):
        logits = self.proj(x)

        if labels is None:
            return logits
        
        loss_fn = nn.CrossEntropyLoss(ignore_index = -100)
        loss = loss_fn(
            logits.view(-1, logits.size(-1)),
            labels.view(-1)
        )
        return loss