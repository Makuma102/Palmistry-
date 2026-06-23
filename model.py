"""
model.py
SmallUNet segmentation model — architecture must match the one used to train best.pt.
Ported 1:1 from palmistry_strict_auto_onefile.py so the checkpoint loads cleanly.
"""
from __future__ import annotations

import torch
import torch.nn as nn

CLASS_MAP = {
    0: "background",
    1: "palm_area",
    2: "life_line",
    3: "head_line",
    4: "heart_line",
    5: "minor_or_unknown_line",
}
LINE_CLASSES = {2: "life_line", 3: "head_line", 4: "heart_line"}


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, dropout=0.0):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
        )

    def forward(self, x):
        return self.block(x)


class SmallUNet(nn.Module):
    def __init__(self, num_classes=6, base=32, dropout=0.0):
        super().__init__()
        self.enc1 = ConvBlock(3, base, dropout=0.0)
        self.enc2 = ConvBlock(base, base * 2, dropout=dropout / 2)
        self.enc3 = ConvBlock(base * 2, base * 4, dropout=dropout)
        self.enc4 = ConvBlock(base * 4, base * 8, dropout=dropout)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = ConvBlock(base * 8, base * 16, dropout=dropout)
        self.up4 = nn.ConvTranspose2d(base * 16, base * 8, 2, stride=2)
        self.dec4 = ConvBlock(base * 16, base * 8, dropout=dropout)
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
        self.dec3 = ConvBlock(base * 8, base * 4, dropout=dropout)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.dec2 = ConvBlock(base * 4, base * 2, dropout=dropout / 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.dec1 = ConvBlock(base * 2, base, dropout=0.0)
        self.out = nn.Conv2d(base, num_classes, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))
        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.out(d1)


def load_model(checkpoint_path: str, device: torch.device):
    """
    Loads best.pt. Checkpoint is a dict with keys:
      model, class_map, input_size, model_size, base, validation_scores
    Falls back to sane defaults (base=32, input_size=512) if metadata is missing.
    """
    ck = torch.load(checkpoint_path, map_location=device)
    base = int(ck.get("base", 32))
    input_size = int(ck.get("input_size", 512))
    val_scores = ck.get("validation_scores", {})
    class_map = ck.get("class_map", CLASS_MAP)

    model = SmallUNet(num_classes=len(class_map), base=base, dropout=0.0).to(device)
    state_dict = ck["model"] if "model" in ck else ck
    model.load_state_dict(state_dict)
    model.eval()
    return model, input_size, val_scores, class_map
