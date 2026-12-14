"""E20. Predict the footprint and clearance of a room given a draft and designer settings."""
import numpy as np
import torch
from torch import nn
from .district import ENVIRONMENTS, SHAPES
from .model import Block
from .voxels import AIR


def settings(d):
    return [ENVIRONMENTS.index(d.environment), SHAPES.index(d.shape), d.room/10, d.openness/10,
            d.symmetry/10, d.rise/6, d.branches/10, d.winding/10, d.hazards/4, d.locks/2]


class RoomTransformer(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        self.env = nn.Embedding(len(ENVIRONMENTS), width)
        self.shape = nn.Embedding(len(SHAPES), width)
        self.sliders = nn.Parameter(torch.randn(8, width))
        self.rows = nn.Parameter(torch.randn(21, width))
        self.draft = nn.Linear(21, width)
        self.blocks = nn.Sequential(Block(width, 4), Block(width, 4), nn.LayerNorm(width))
        self.out = nn.Linear(width, 21*2)
        # Preserve narrow draft details and learn how much to mirror across the room axis.
        self.detail = nn.Sequential(nn.Linear(5, 16), nn.GELU(), nn.Linear(16, 1))

    def forward(self, controls, draft):
        tokens = torch.stack([self.env(controls[:,0].long()), self.shape(controls[:,1].long())], 1)
        sliders = controls[:,2:,None] * self.sliders
        x = torch.cat([tokens, sliders, self.rows + self.draft(draft)], 1)
        y = self.out(self.blocks(x)[:, -21:]).reshape(-1, 21, 21, 2)
        floor, clearance = y.unbind(-1)
        local = torch.stack([draft, draft.flip(-1), controls[:,4,None,None].expand_as(draft),
                             floor, floor.flip(-1)], -1)
        return floor + self.detail(local).squeeze(-1), clearance*5 + 8

    @torch.inference_mode()
    def plans(self, d, drafts):
        dev = self.rows.device
        inputs = torch.tensor([settings(d)], device=dev).expand(len(drafts), -1)
        floor = (drafts[:,:,6:27,6:27] == AIR).any(1)
        logits, height = self(inputs, torch.as_tensor(floor, dtype=torch.float32, device=dev))
        return torch.where(logits > 0, height.round().clamp(4, 23), 0).cpu().numpy().astype(np.int8)
