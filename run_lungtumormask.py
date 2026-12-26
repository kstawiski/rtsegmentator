#!/usr/bin/env python3
"""Run the LungTumorMask checkpoint with current PyTorch/MONAI releases."""

from __future__ import annotations

import argparse
import sys
from functools import partial
from pathlib import Path
from types import ModuleType

import monai.transforms
import nibabel as nib
import numpy as np
import torch
from monai.networks.blocks import Convolution
from monai.networks.layers.factories import Act, Norm
from monai.networks.layers.simplelayers import SkipConnection
from torch import nn


class DoubleUNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        channels = (64, 128, 256, 512, 1024)
        strides = (2, 2, 2, 2)

        def down(inc: int, outc: int, stride: int) -> nn.Module:
            return Convolution(3, inc, outc, strides=stride, kernel_size=3,
                               act=Act.PRELU, norm=Norm.INSTANCE)

        def up(inc: int, outc: int, stride: int, top: bool) -> nn.Module:
            return Convolution(3, inc, outc, strides=stride, kernel_size=3,
                               act=Act.PRELU, norm=Norm.INSTANCE,
                               conv_only=top, is_transposed=True)

        def block(inc: int, outc: int, remaining: tuple[int, ...],
                  remaining_strides: tuple[int, ...], top: bool):
            current, stride = remaining[0], remaining_strides[0]
            if len(remaining) > 2:
                branch1, branch2 = block(current, current, remaining[1:],
                                         remaining_strides[1:], False)
                up_channels = current * 2
            else:
                bottom = down(current, remaining[1], 1)
                branch1 = branch2 = bottom
                up_channels = current + remaining[1]
            return (
                nn.Sequential(down(inc, current, stride), SkipConnection(branch1),
                              up(up_channels, outc, stride, top)),
                nn.Sequential(down(inc, current, stride), SkipConnection(branch2),
                              up(up_channels, outc, stride, top)),
            )

        self.model1, self.model2 = block(1, 1, channels, strides, True)
        self.activation = nn.Sigmoid()

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.activation(self.model1(value))


def publisher_functions(source: Path):
    """Import the publisher's own preparation and restoration, which were written for MONAI 0.8."""
    lungmask = ModuleType("lungmask")
    lungmask.mask = None  # run_task.py has segmented the lungs with the same network before this program.
    sys.modules["lungmask"] = lungmask
    monai.transforms.AddChanneld = partial(monai.transforms.EnsureChannelFirstd, channel_dim="no_channel")
    sys.path.insert(0, str(source))
    from lungtumormask import dataprocessing
    dataprocessing.Resize = lambda size, mode: lambda image: np.asarray(monai.transforms.Resize(size, mode=mode)(image))
    return dataprocessing


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--lung-mask", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    publisher = publisher_functions(args.source)
    source = nib.load(args.input)
    lungs = np.asarray(nib.load(args.lung_mask).dataobj).astype(np.uint8)
    if source.shape != lungs.shape:
        raise SystemExit(f"Input/lung-mask shape mismatch: {source.shape} != {lungs.shape}")

    boxes = [publisher.calculate_extremes(lungs, label) for label in (1, 2)]
    boxes = [box for box in boxes if all(start < stop for start, stop in box)]
    if not boxes:  # An empty result would say that the lungs hold no tumour.
        raise SystemExit("No lung was found in this CT, so the model could not look for tumours.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DoubleUNet().to(device)
    state = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()

    result = np.zeros(source.shape, dtype=np.float32)
    for extremes in boxes:
        lung, _ = publisher.process_lung_scan({"image": str(args.input), "image_meta_dict": {"affine": None}}, extremes)
        with torch.inference_mode():
            probability = model(torch.as_tensor(np.asarray(lung))[None].to(device)).squeeze().cpu().numpy()
        probability = publisher.voxel_space(publisher.remove_pad(probability, np.asarray(lung)[0]), extremes)
        tumor = publisher.stitch(source.shape, (probability >= args.threshold).astype(int), extremes)
        result = np.maximum(result, tumor)
    for index in range(result.shape[-1]):
        result[..., index] = publisher.binary_closing(result[..., index], footprint=publisher.disk(radius=1))
    result = result.astype(np.uint8)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(result, source.affine, source.header), args.output)


if __name__ == "__main__":
    main()
