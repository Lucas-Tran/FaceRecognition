from torch import nn
from torch.nn import *
import torch.nn.functional as F
from torchvision.models import resnet50, ResNet50_Weights

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

class FaceModel(Module):
    def __init__(self):
        super(FaceModel, self).__init__()
        self.backbone = resnet50(weights=ResNet50_Weights.DEFAULT)
        for param in self.backbone.parameters():
            param.requires_grad = False
        for param in self.backbone.layer4.parameters():
            param.requires_grad = True
        self.backbone.fc = nn.Sequential(
            Linear(2048, 512, bias=False),
            BatchNorm1d(512)
        )

    def forward(self, x):
        return F.normalize(self.backbone(x), p=2, dim=1)

    def state_dict(self, *args, **kwargs):
        full_state = super().state_dict(*args, **kwargs)
        return {
            k: v for k, v in full_state.items()
            if k.startswith(("backbone.layer4.", "backbone.fc."))
        }