from torch.nn import *
import torch
import torch.nn.functional as F

class TripletLoss(Module):
    def __init__(self, margin=0.2):
        super(TripletLoss, self).__init__()
        self.margin = margin

    def forward(self, anchor, positive, negative):
        return torch.clamp(
            F.pairwise_distance(anchor, positive, p=2) -
            F.pairwise_distance(anchor, negative, p=2) +
            self.margin,
            min=0
        ).mean()