from __future__ import annotations

from typing import Literal

import torch
from torch import nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TinyImageEncoder(nn.Module):
    def __init__(self, base: int = 32) -> None:
        super().__init__()
        self.stem = ConvBlock(3, base)
        self.down1 = ConvBlock(base, base * 2)
        self.down2 = ConvBlock(base * 2, base * 4)
        self.down3 = ConvBlock(base * 4, base * 8)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        f1 = self.stem(x)
        f2 = self.down1(self.pool(f1))
        f3 = self.down2(self.pool(f2))
        f4 = self.down3(self.pool(f3))
        return [f1, f2, f3, f4]


class ShallowMaskHead(nn.Module):
    def __init__(self, base: int = 32) -> None:
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv2d(base * 8, base * 4, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(base * 4, 1, 1),
        )

    def forward(self, feats: list[torch.Tensor]) -> torch.Tensor:
        x = self.head(feats[-1])
        return F.interpolate(x, size=feats[0].shape[-2:], mode="bilinear", align_corners=False)


class UNetDecoder(nn.Module):
    def __init__(self, base: int = 32) -> None:
        super().__init__()
        self.up3 = ConvBlock(base * 8 + base * 4, base * 4)
        self.up2 = ConvBlock(base * 4 + base * 2, base * 2)
        self.up1 = ConvBlock(base * 2 + base, base)
        self.out = nn.Conv2d(base, 1, 1)

    def forward(self, feats: list[torch.Tensor]) -> torch.Tensor:
        f1, f2, f3, f4 = feats
        x = F.interpolate(f4, size=f3.shape[-2:], mode="bilinear", align_corners=False)
        x = self.up3(torch.cat([x, f3], dim=1))
        x = F.interpolate(x, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        x = self.up2(torch.cat([x, f2], dim=1))
        x = F.interpolate(x, size=f1.shape[-2:], mode="bilinear", align_corners=False)
        x = self.up1(torch.cat([x, f1], dim=1))
        return self.out(x)


class FPNDecoder(nn.Module):
    def __init__(self, base: int = 32) -> None:
        super().__init__()
        self.lats = nn.ModuleList([nn.Conv2d(base * k, base, 1) for k in [1, 2, 4, 8]])
        self.smooth = ConvBlock(base, base)
        self.out = nn.Conv2d(base, 1, 1)

    def forward(self, feats: list[torch.Tensor]) -> torch.Tensor:
        p = self.lats[-1](feats[-1])
        for feat, lat in zip(reversed(feats[:-1]), reversed(self.lats[:-1])):
            p = F.interpolate(p, size=feat.shape[-2:], mode="bilinear", align_corners=False) + lat(feat)
        return self.out(self.smooth(p))


class SegFormerMLPDecoder(nn.Module):
    def __init__(self, base: int = 32) -> None:
        super().__init__()
        self.proj = nn.ModuleList([nn.Conv2d(base * k, base, 1) for k in [1, 2, 4, 8]])
        self.fuse = nn.Sequential(nn.Conv2d(base * 4, base * 2, 1), nn.GELU(), nn.Conv2d(base * 2, 1, 1))

    def forward(self, feats: list[torch.Tensor]) -> torch.Tensor:
        size = feats[0].shape[-2:]
        xs = [F.interpolate(p(f), size=size, mode="bilinear", align_corners=False) for f, p in zip(feats, self.proj)]
        return self.fuse(torch.cat(xs, dim=1))


class MedSAMStylePromptDecoder(nn.Module):
    def __init__(self, base: int = 32) -> None:
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, base * 8, 1, 1) * 0.02)
        self.refine = nn.Sequential(
            nn.Conv2d(base * 8, base * 4, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(base * 4, base * 2, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(base * 2, 1, 1),
        )

    def forward(self, feats: list[torch.Tensor]) -> torch.Tensor:
        x = feats[-1] + self.query
        x = self.refine(x)
        return F.interpolate(x, size=feats[0].shape[-2:], mode="bilinear", align_corners=False)


class MaskDecoderProbeModel(nn.Module):
    def __init__(self, decoder_type: Literal["shallow", "unet", "fpn", "segformer", "medsam"] = "unet", base: int = 32, freeze_encoder: bool = False) -> None:
        super().__init__()
        self.decoder_type = decoder_type
        self.encoder = TinyImageEncoder(base=base)
        if decoder_type == "shallow":
            self.decoder = ShallowMaskHead(base=base)
        elif decoder_type == "unet":
            self.decoder = UNetDecoder(base=base)
        elif decoder_type == "fpn":
            self.decoder = FPNDecoder(base=base)
        elif decoder_type == "segformer":
            self.decoder = SegFormerMLPDecoder(base=base)
        elif decoder_type == "medsam":
            self.decoder = MedSAMStylePromptDecoder(base=base)
        else:
            raise ValueError(f"Unknown decoder_type: {decoder_type}")
        if freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


def build_mask_decoder_probe(decoder_type: str, base: int = 32, freeze_encoder: bool = False) -> MaskDecoderProbeModel:
    return MaskDecoderProbeModel(decoder_type=decoder_type, base=base, freeze_encoder=freeze_encoder)
