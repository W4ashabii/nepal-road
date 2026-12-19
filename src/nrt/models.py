"""U-Net and UNet++ for thin-road segmentation (ResNet-34 encoder).

Thin-road adjustments from the working document:
  * optional 2x bilinear input upsample (a 1-2 px road becomes 2-4 px),
  * stride-1 stem without max-pooling,
  * 4 downsampling stages instead of 5 (total stride 8),
  * skip connections kept at full resolution.

The encoder is a standard ResNet-34 body without the ImageNet stem
strides; pretrained weights are optional (offline runs use random init).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1, norm="bn"):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False)
        self.bn1 = make_norm(norm, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False)
        self.bn2 = make_norm(norm, out_ch)
        self.down = None
        if stride != 1 or in_ch != out_ch:
            self.down = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride, bias=False),
                make_norm(norm, out_ch))

    def forward(self, x):
        y = F.relu(self.bn1(self.conv1(x)), inplace=True)
        y = self.bn2(self.conv2(y))
        r = x if self.down is None else self.down(x)
        return F.relu(y + r, inplace=True)


def make_norm(kind, ch):
    """BatchNorm is noisy at batch 2-4; GroupNorm is the fallback."""
    if kind == "gn":
        groups = 8 if ch % 8 == 0 else 1
        return nn.GroupNorm(groups, ch)
    return nn.BatchNorm2d(ch)


class ResNet34Encoder(nn.Module):
    """ResNet-34 with a stride-1 stem and 4 stages (downsample x8)."""

    def __init__(self, in_ch=6, layers=(3, 4, 6, 3), widths=(64, 128, 256, 512), norm="bn"):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, 64, 7, stride=1, padding=3, bias=False),  # no stride
            make_norm(norm, 64), nn.ReLU(inplace=True))                # no maxpool
        stages = []
        ch = 64
        for i, (n, w) in enumerate(zip(layers, widths)):
            blocks = [BasicBlock(ch, w, stride=1 if i == 0 else 2, norm=norm)]
            blocks += [BasicBlock(w, w, norm=norm) for _ in range(n - 1)]
            stages.append(nn.Sequential(*blocks))
            ch = w
        self.stages = nn.ModuleList(stages)
        self.out_channels = (64,) + widths  # stem + stages

    def forward(self, x):
        feats = []
        x = self.stem(x)
        feats.append(x)              # full resolution, 64 ch
        for st in self.stages:
            x = st(x)
            feats.append(x)          # 1/2, 1/4, 1/8  (stage0 keeps full res)
        # feats: [1x64, 1x64, 1/2x128, 1/4x256, 1/8x512]
        return feats


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, norm="bn"):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, 1, 1, bias=False),
            make_norm(norm, out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False),
            make_norm(norm, out_ch), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.net(x)


class UNet(nn.Module):
    def __init__(self, in_ch=6, out_ch=1, base=32, input_upsample=2, norm="bn"):
        super().__init__()
        self.input_upsample = input_upsample
        self.encoder = ResNet34Encoder(in_ch=in_ch, norm=norm)
        # decoder channels, from bottleneck up
        chs = [512, 256, 128, 64, 64]
        self.up = nn.ModuleList()
        self.conv = nn.ModuleList()
        for i in range(4):
            self.up.append(nn.ConvTranspose2d(chs[i], chs[i + 1], 2, 2))
            skip = self.encoder.out_channels[3 - i]  # stage matching this decoder level
            self.conv.append(ConvBlock(chs[i + 1] + skip, chs[i + 1], norm=norm))
        self.head = nn.Conv2d(64, out_ch, 1)

    def forward(self, x):
        if self.input_upsample > 1:
            x = F.interpolate(x, scale_factor=self.input_upsample,
                             mode="bilinear", align_corners=False)
        feats = self.encoder(x)          # stem + 4 stages
        d = feats[-1]
        for i in range(4):
            d = self.up[i](d)
            s = feats[-(i + 2)]
            if d.shape[-2:] != s.shape[-2:]:
                d = F.interpolate(d, size=s.shape[-2:], mode="bilinear",
                                  align_corners=False)
            d = self.conv[i](torch.cat([d, s], dim=1))
        out = self.head(d)
        if self.input_upsample > 1:
            out = F.interpolate(out, scale_factor=1 / self.input_upsample,
                               mode="bilinear", align_corners=False)
        return out


class UNetPlusPlus(nn.Module):
    """UNet++ (nested dense skips) on the same ResNet-34 encoder.

    Node X[i][j]: depth i (i=0 full resolution), decoder column j.
    X[i][j] = conv([X[i][0..j-1], up(X[i+1][j-1])]).
    Returns the top-resolution node of the last column (optionally all
    columns for deep supervision).
    """

    def __init__(self, in_ch=6, out_ch=1, base=32, input_upsample=2,
                 deep_supervision=False, norm="bn"):
        super().__init__()
        self.input_upsample = input_upsample
        self.deep_supervision = deep_supervision
        self.encoder = ResNet34Encoder(in_ch=in_ch, norm=norm)
        enc_ch = self.encoder.out_channels  # stem + 4 stages -> 5 levels
        # we use levels 1..4 (the four stages) as X[i][0], i=0..3
        widths = [32, 32, 32, 32]
        self.widths = widths
        self.up = nn.ModuleDict()
        self.node = nn.ModuleDict()
        L = 4  # number of columns / depths
        for j in range(1, L):
            for i in range(L - j):
                key = f"{i}_{j}"
                skip_ch = sum(widths[i] if k > 0 else enc_ch[i + 1] for k in range(j))
                self.up[key] = nn.ConvTranspose2d(
                    widths[i + 1] if j > 1 else enc_ch[i + 2], widths[i], 2, 2)
                self.node[key] = ConvBlock(skip_ch + widths[i], widths[i], norm=norm)
        self.heads = nn.ModuleList([nn.Conv2d(widths[0], out_ch, 1) for _ in range(L - 1)])

    def forward(self, x):
        if self.input_upsample > 1:
            x = F.interpolate(x, scale_factor=self.input_upsample,
                             mode="bilinear", align_corners=False)
        feats = self.encoder(x)  # 5 maps: stem + 4 stages
        X = {(i, 0): feats[i + 1] for i in range(4)}
        L = 4
        for j in range(1, L):
            for i in range(L - j):
                key = f"{i}_{j}"
                ups = self.up[key](X[(i + 1, j - 1)])
                skips = [X[(i, k)] for k in range(j)]
                if ups.shape[-2:] != skips[0].shape[-2:]:
                    ups = F.interpolate(ups, size=skips[0].shape[-2:],
                                        mode="bilinear", align_corners=False)
                X[(i, j)] = self.node[key](torch.cat(skips + [ups], dim=1))
        outs = [self.heads[j - 1](X[(0, j)]) for j in range(1, L)]
        if self.input_upsample > 1:
            outs = [F.interpolate(o, scale_factor=1 / self.input_upsample,
                                  mode="bilinear", align_corners=False) for o in outs]
        return outs if self.deep_supervision else outs[-1]


class FMUNet(nn.Module):
    """Frozen Copernicus-FM encoder + lightweight upsampling decoder head."""

    def __init__(self, in_ch=6, out_ch=1, input_upsample=1, norm="bn",
                 fm_kernel=4, decoder_ch=128):
        super().__init__()
        from .fm import CopernicusFeatureExtractor
        self.input_upsample = input_upsample
        self.fm_kernel = fm_kernel
        self.encoder = CopernicusFeatureExtractor(kernel_size=fm_kernel)
        # 3 intermediate maps, each 768 ch, at H/kernel resolution
        self.reduce = nn.Sequential(
            nn.Conv2d(768 * 3, decoder_ch, 1, bias=False),
            make_norm(norm, decoder_ch), nn.ReLU(inplace=True))
        n_up = int(round(math.log2(fm_kernel)))
        self.up = nn.ModuleList()
        self.conv = nn.ModuleList()
        for _ in range(n_up):
            self.up.append(nn.ConvTranspose2d(decoder_ch, decoder_ch, 2, 2))
            self.conv.append(ConvBlock(decoder_ch, decoder_ch, norm=norm))
        self.head = nn.Conv2d(decoder_ch, out_ch, 1)

    def forward(self, x):
        if self.input_upsample > 1:
            x = F.interpolate(x, scale_factor=self.input_upsample,
                              mode="bilinear", align_corners=False)
        feats = self.encoder(x)
        d = self.reduce(torch.cat(feats, dim=1))
        for up, conv in zip(self.up, self.conv):
            d = conv(up(d))
        if d.shape[-2:] != x.shape[-2:]:
            d = F.interpolate(d, size=x.shape[-2:], mode="bilinear",
                              align_corners=False)
        out = self.head(d)
        if self.input_upsample > 1:
            out = F.interpolate(out, scale_factor=1 / self.input_upsample,
                               mode="bilinear", align_corners=False)
        return out


def build_model(name, in_ch=6, out_ch=1, input_upsample=2, deep_supervision=False, norm="bn",
                fm_kernel=4):
    name = name.lower()
    if name in ("unet", "u-net"):
        return UNet(in_ch, out_ch, input_upsample=input_upsample, norm=norm)
    if name in ("unet++", "unetpp", "unet_plus_plus"):
        return UNetPlusPlus(in_ch, out_ch, input_upsample=input_upsample,
                            deep_supervision=deep_supervision, norm=norm)
    if name in ("fm-unet", "fm_unet", "fm"):
        return FMUNet(in_ch, out_ch, input_upsample=1, norm=norm, fm_kernel=fm_kernel)
    raise ValueError(f"unknown model {name}")
