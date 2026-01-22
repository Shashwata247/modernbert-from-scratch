import torch
import torch.nn as nn
import torch.nn.functional as F

class GeGLU(nn.Module):
    def __init__(self, hidden_size, intermediate_size):
        super().__init__()
        self.fc1 = nn.Linear(hidden_size, 2 * intermediate_size, bias = False)
        self.fc2 = nn.Linear(intermediate_size, hidden_size, bias = False)

    def forward(self,x):
        a, b = self.fc1(x).chunk(2, dim = -1)
        x = F.gelu(a) * b
        return self.fc2(x)