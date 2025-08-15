import torch.nn as nn

class TSBackbone(nn.Module):
    """x: [B,T,F] -> h: [B,T',D]"""
    def __init__(self, d_model: int):
        super().__init__()
        self.d_model = d_model
