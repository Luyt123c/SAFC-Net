"""PyTorch reference implementation of SAFC-Net.

The implementation follows the method definitions in the paper:
  - fixed Haar decomposition;
  - progressive structure map P_0 -> P_1 -> P_2 -> P_3;
  - structure-map-guided high/low-frequency refinement;
  - pixel-wise frequency scheduling at three decoder stages.

This file contains only standard PyTorch dependencies.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple, Union

import torch
from torch import Tensor, nn
import torch.nn.functional as F


def _group_count(channels: int, maximum: int = 8) -> int:
    for groups in range(min(maximum, channels), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


class ConvNormAct(nn.Sequential):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Union[int, Tuple[int, int]] = 3,
        stride: int = 1,
        padding: Optional[Union[int, Tuple[int, int]]] = None,
        groups: int = 1,
        activation: bool = True,
    ) -> None:
        if padding is None:
            if isinstance(kernel_size, tuple):
                padding = tuple(k // 2 for k in kernel_size)
            else:
                padding = kernel_size // 2
        layers: List[nn.Module] = [
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size,
                stride=stride,
                padding=padding,
                groups=groups,
                bias=False,
            ),
            nn.GroupNorm(_group_count(out_channels), out_channels),
        ]
        if activation:
            layers.append(nn.GELU())
        super().__init__(*layers)


class ResidualConvBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = ConvNormAct(channels, channels, 3)
        self.conv2 = ConvNormAct(channels, channels, 3, activation=False)
        self.act = nn.GELU()

    def forward(self, x: Tensor) -> Tensor:
        return self.act(x + self.conv2(self.conv1(x)))


class DepthwiseProjection(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3) -> None:
        super().__init__()
        self.depthwise = ConvNormAct(
            channels,
            channels,
            kernel_size,
            groups=channels,
        )
        self.pointwise = ConvNormAct(channels, channels, 1, activation=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.pointwise(self.depthwise(x))


class SqueezeExcitation(nn.Module):
    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1),
            nn.GELU(),
            nn.Conv2d(hidden, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x * self.net(x)


class GlobalContextBlock(nn.Module):
    """Spatial-attention pooling followed by channel-wise context injection."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.mask = nn.Conv2d(channels, 1, 1)
        self.transform = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.GroupNorm(1, hidden),
            nn.GELU(),
            nn.Conv2d(hidden, channels, 1),
        )

    def forward(self, x: Tensor) -> Tensor:
        b, c, h, w = x.shape
        weights = self.mask(x).reshape(b, 1, h * w)
        weights = weights.softmax(dim=-1)
        values = x.reshape(b, c, h * w)
        context = torch.bmm(values, weights.transpose(1, 2)).reshape(b, c, 1, 1)
        return x + self.transform(context)


class HaarDecomposition(nn.Module):
    """Fixed, orthonormal 2D Haar transform with stride 2."""

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        pad_h = x.shape[-2] % 2
        pad_w = x.shape[-1] % 2
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")

        x00 = x[..., 0::2, 0::2]
        x01 = x[..., 0::2, 1::2]
        x10 = x[..., 1::2, 0::2]
        x11 = x[..., 1::2, 1::2]

        ll = (x00 + x01 + x10 + x11) * 0.5
        lh = (-x00 - x01 + x10 + x11) * 0.5
        hl = (-x00 + x01 - x10 + x11) * 0.5
        hh = (x00 - x01 - x10 + x11) * 0.5
        return ll, lh, hl, hh


class WindowAttentionBlock(nn.Module):
    """Single local-window self-attention block used in the high-frequency path."""

    def __init__(
        self,
        channels: int,
        num_heads: int = 4,
        window_size: int = 8,
        mlp_ratio: float = 2.0,
    ) -> None:
        super().__init__()
        if channels % num_heads != 0:
            raise ValueError("channels must be divisible by num_heads")
        self.channels = channels
        self.window_size = window_size
        self.norm1 = nn.LayerNorm(channels)
        self.attn = nn.MultiheadAttention(channels, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(channels)
        hidden = int(channels * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.GELU(),
            nn.Linear(hidden, channels),
        )
        self.position = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)

    def _partition(self, x: Tensor) -> Tuple[Tensor, Tuple[int, int, int, int]]:
        b, c, h, w = x.shape
        ws = min(self.window_size, h, w)
        pad_h = (ws - h % ws) % ws
        pad_w = (ws - w % ws) % ws
        x = F.pad(x, (0, pad_w, 0, pad_h))
        hp, wp = h + pad_h, w + pad_w
        windows = (
            x.permute(0, 2, 3, 1)
            .reshape(b, hp // ws, ws, wp // ws, ws, c)
            .permute(0, 1, 3, 2, 4, 5)
            .reshape(-1, ws * ws, c)
        )
        return windows, (h, w, hp, wp)

    def _reverse(self, windows: Tensor, shape: Tuple[int, int, int, int], batch: int) -> Tensor:
        h, w, hp, wp = shape
        ws = min(self.window_size, h, w)
        c = windows.shape[-1]
        x = (
            windows.reshape(batch, hp // ws, wp // ws, ws, ws, c)
            .permute(0, 1, 3, 2, 4, 5)
            .reshape(batch, hp, wp, c)
            .permute(0, 3, 1, 2)
        )
        return x[..., :h, :w]

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.position(x)
        windows, shape = self._partition(x)
        attn_input = self.norm1(windows)
        attended, _ = self.attn(attn_input, attn_input, attn_input, need_weights=False)
        windows = windows + attended
        windows = windows + self.mlp(self.norm2(windows))
        return self._reverse(windows, shape, x.shape[0])


class InitialStructureMap(nn.Module):
    def __init__(self, in_channels: int) -> None:
        super().__init__()
        hidden = max(in_channels // 4, 32)
        self.haar = HaarDecomposition()
        self.align = ConvNormAct(in_channels, hidden, 1)
        self.project = ConvNormAct(hidden, hidden, 1)
        self.large_kernel = ConvNormAct(hidden, hidden, 9, groups=hidden)
        self.context = GlobalContextBlock(hidden)
        self.recalibrate = SqueezeExcitation(hidden)
        self.predict = nn.Conv2d(hidden, 1, 1)

    def forward(self, bottleneck: Tensor) -> Tensor:
        ll, _, _, _ = self.haar(bottleneck)
        low = self.align(ll)
        low = F.interpolate(low, size=bottleneck.shape[-2:], mode="bilinear", align_corners=False)
        low = self.project(low)
        low = self.large_kernel(low)
        low = self.context(low)
        low = self.recalibrate(low)
        return torch.sigmoid(self.predict(low))


class HighFrequencyBranch(nn.Module):
    def __init__(self, channels: int, num_heads: int = 4, window_size: int = 8) -> None:
        super().__init__()
        self.structure = WindowAttentionBlock(channels, num_heads, window_size)
        self.anchor_head = nn.Conv2d(channels, 1, 1)
        self.output = DepthwiseProjection(channels, 3)

    def forward(self, high: Tensor) -> Tuple[Tensor, Tensor]:
        response = self.structure(high)
        anchor = torch.sigmoid(self.anchor_head(response))
        refined = high + anchor * self.output(response)
        return refined, anchor


class LowFrequencyBranch(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.structure_map_projection = ConvNormAct(1, channels, 3)
        self.local = nn.Sequential(
            ConvNormAct(channels, channels, 9, groups=channels),
            ConvNormAct(channels, channels, 1),
        )
        self.direction_h = ConvNormAct(channels, channels, (1, 9), groups=channels)
        self.direction_v = ConvNormAct(channels, channels, (9, 1), groups=channels)
        self.direction_project = ConvNormAct(channels, channels, 1)
        self.context = GlobalContextBlock(channels)
        self.modulation = nn.Conv2d(channels * 3, 1, 1)
        self.output = nn.Sequential(
            ConvNormAct(channels * 3, channels, 1),
            DepthwiseProjection(channels, 3),
        )
        self.contour_head = nn.Conv2d(channels, 1, 1)

    def forward(self, low: Tensor, structure_map: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        structure_map = F.interpolate(structure_map, size=low.shape[-2:], mode="bilinear", align_corners=False)
        structure_map_feature = self.structure_map_projection(structure_map)

        local = self.local(low)
        directional = self.direction_project(self.direction_h(low) + self.direction_v(low))
        context = self.context(low)

        modulation = torch.sigmoid(self.modulation(torch.cat([local, directional, structure_map_feature], dim=1)))
        response = self.output(torch.cat([local, directional, context], dim=1))
        refined = low + modulation * response
        contour = torch.sigmoid(self.contour_head(refined))
        return refined, contour, structure_map


class PixelWiseFrequencyScheduler(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        reduced = max(channels // 4, 8)
        self.base_projection = ConvNormAct(channels, channels, 1)
        self.reduce_base = ConvNormAct(channels, reduced, 1)
        self.reduce_high = ConvNormAct(channels, reduced, 1)
        self.reduce_low = ConvNormAct(channels, reduced, 1)
        self.reduce_structure_map = ConvNormAct(1, reduced, 1)
        scheduler_channels = reduced * 4
        self.logits = nn.Sequential(
            ConvNormAct(
                scheduler_channels,
                scheduler_channels,
                3,
                groups=scheduler_channels,
            ),
            nn.Conv2d(scheduler_channels, 2, 1),
        )
        self.refine = ResidualConvBlock(channels)
        self.structure_map_head = nn.Conv2d(channels, 1, 1)
        self.output_head = nn.Conv2d(channels, channels, 1)

    def forward(
        self,
        decoder_feature: Tensor,
        high: Tensor,
        low: Tensor,
        structure_map: Tensor,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        base = self.base_projection(decoder_feature)
        structure_map = F.interpolate(structure_map, size=base.shape[-2:], mode="bilinear", align_corners=False)
        scheduler_input = torch.cat(
            [
                self.reduce_base(base),
                self.reduce_high(high),
                self.reduce_low(low),
                self.reduce_structure_map(structure_map),
            ],
            dim=1,
        )
        weights = self.logits(scheduler_input).softmax(dim=1)
        fused = base + weights[:, 0:1] * high + weights[:, 1:2] * low
        fused = self.refine(fused)
        updated_structure_map = torch.sigmoid(self.structure_map_head(fused))
        output = self.output_head(fused)
        return output, updated_structure_map, weights


class PFCM(nn.Module):
    """Progressive Frequency Coordination Module."""

    def __init__(self, channels: int, num_heads: int = 4, window_size: int = 8) -> None:
        super().__init__()
        self.haar = HaarDecomposition()
        self.low_alignment = ConvNormAct(channels, channels, 1)
        self.high_alignment = ConvNormAct(channels * 3, channels, 1)
        self.high_branch = HighFrequencyBranch(channels, num_heads, window_size)
        self.low_branch = LowFrequencyBranch(channels)
        self.scheduler = PixelWiseFrequencyScheduler(channels)

    def forward(self, feature: Tensor, structure_map: Tensor) -> Dict[str, Tensor]:
        target_size = feature.shape[-2:]
        ll, lh, hl, hh = self.haar(feature)
        low = self.low_alignment(ll)
        high = self.high_alignment(torch.cat([lh, hl, hh], dim=1))
        low = F.interpolate(low, size=target_size, mode="bilinear", align_corners=False)
        high = F.interpolate(high, size=target_size, mode="bilinear", align_corners=False)

        high, anchor = self.high_branch(high)
        low, contour, propagated_structure_map = self.low_branch(low, structure_map)
        output, updated_structure_map, weights = self.scheduler(
            feature,
            high,
            low,
            propagated_structure_map,
        )
        return {
            "feature": output,
            "structure_map": updated_structure_map,
            "anchor": anchor,
            "contour": contour,
            "frequency_weights": weights,
        }


class DownStage(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.down = ConvNormAct(in_channels, out_channels, 3, stride=2)
        self.refine = ResidualConvBlock(out_channels)

    def forward(self, x: Tensor) -> Tensor:
        return self.refine(self.down(x))


class DecoderStage(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.up_projection = ConvNormAct(in_channels, out_channels, 1)
        self.skip_projection = ConvNormAct(skip_channels, out_channels, 1)
        self.fuse = nn.Sequential(
            ConvNormAct(out_channels * 2, out_channels, 3),
            ResidualConvBlock(out_channels),
        )

    def forward(self, x: Tensor, skip: Tensor) -> Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = self.up_projection(x)
        skip = self.skip_projection(skip)
        return self.fuse(torch.cat([x, skip], dim=1))


class SAFCNet(nn.Module):
    """Structure-Aware Frequency Coordination Network.

    Args:
        in_channels: Number of image channels. Use 3 for RGB and 1 for grayscale.
        num_classes: 1 for binary segmentation and 4 for ACDC.
        base_channels: Base width from the paper; the reported setting is 32.
        return_aux: Return structural maps required by the auxiliary losses.
    """

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 1,
        base_channels: int = 32,
        num_heads: int = 4,
        window_size: int = 8,
        return_aux: bool = False,
    ) -> None:
        super().__init__()
        if base_channels % num_heads != 0:
            raise ValueError("base_channels must be divisible by num_heads")
        self.return_aux = return_aux

        c1, c2, c3, cb = (
            base_channels * 2,
            base_channels * 4,
            base_channels * 8,
            base_channels * 16,
        )
        self.stem = nn.Sequential(
            ConvNormAct(in_channels, base_channels, 3),
            ResidualConvBlock(base_channels),
        )
        self.encoder1 = DownStage(base_channels, c1)
        self.encoder2 = DownStage(c1, c2)
        self.encoder3 = DownStage(c2, c3)
        self.bottleneck = DownStage(c3, cb)

        self.structure_map_initializer = InitialStructureMap(cb)

        self.decoder3 = DecoderStage(cb, c3, c3)
        self.pfcm3 = PFCM(c3, num_heads, window_size)
        self.decoder2 = DecoderStage(c3, c2, c2)
        self.pfcm2 = PFCM(c2, num_heads, window_size)
        self.decoder1 = DecoderStage(c2, c1, c1)
        self.pfcm1 = PFCM(c1, num_heads, window_size)

        self.segmentation_head = nn.Sequential(
            ConvNormAct(c1, base_channels, 3),
            nn.Conv2d(base_channels, num_classes, 1),
        )
        self.apply(self._initialize_weights)

    @staticmethod
    def _initialize_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Conv2d):
            nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, (nn.GroupNorm, nn.LayerNorm)):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(
        self,
        x: Tensor,
        return_aux: Optional[bool] = None,
    ) -> Union[Tensor, Dict[str, Union[Tensor, List[Tensor]]]]:
        input_size = x.shape[-2:]
        stem = self.stem(x)
        e1 = self.encoder1(stem)
        e2 = self.encoder2(e1)
        e3 = self.encoder3(e2)
        bottleneck = self.bottleneck(e3)

        p0 = self.structure_map_initializer(bottleneck)

        d3 = self.decoder3(bottleneck, e3)
        stage3 = self.pfcm3(d3, p0)

        d2 = self.decoder2(stage3["feature"], e2)
        stage2 = self.pfcm2(d2, stage3["structure_map"])

        d1 = self.decoder1(stage2["feature"], e1)
        stage1 = self.pfcm1(d1, stage2["structure_map"])

        logits = self.segmentation_head(stage1["feature"])
        logits = F.interpolate(logits, size=input_size, mode="bilinear", align_corners=False)

        if return_aux is None:
            return_aux = self.return_aux
        if not return_aux:
            return logits

        stages = [stage3, stage2, stage1]
        return {
            "logits": logits,
            "anchors": [stage["anchor"] for stage in stages],
            "contours": [stage["contour"] for stage in stages],
            "structure_maps": [p0] + [stage["structure_map"] for stage in stages],
            "frequency_weights": [stage["frequency_weights"] for stage in stages],
        }


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


if __name__ == "__main__":
    model = SAFCNet(
        in_channels=3,
        num_classes=1,
        base_channels=32,
        num_heads=4,
        window_size=8,
        return_aux=True,
    )
    model.eval()
    sample = torch.randn(1, 3, 256, 256)
    with torch.inference_mode():
        result = model(sample)

    print(f"Parameters: {count_parameters(model) / 1e6:.2f} M")
    print("Logits:", tuple(result["logits"].shape))
    print("Anchors:", [tuple(item.shape) for item in result["anchors"]])
    print("Contours:", [tuple(item.shape) for item in result["contours"]])
    print("Structure maps:", [tuple(item.shape) for item in result["structure_maps"]])
    print("Frequency weights:", [tuple(item.shape) for item in result["frequency_weights"]])
