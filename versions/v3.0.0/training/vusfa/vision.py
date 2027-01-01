"""Frozen historical Keras ResNet-50 candidate, ported without torchvision.

This is the exact architecture/load mapping tested in probe_keras_v02.py:
Keras 1.2.2 bottlenecks, biased convolutions, first-1x1 downsampling, valid
3x3 max pool, BN epsilon 1e-3 (running_std stored as variance), fixed 7x7
average pool. The candidate is not claimed bit-identical to original HDF5
scene features; the numerical/provenance caveat is recorded in docs.
"""
import hashlib
from pathlib import Path

import h5py
import numpy as np
from PIL import Image
import torch
from torch import nn


VISION_WEIGHT_MD5 = "a268eb855778b3df3c7506639542a6af"


def _conv(cin, cout, kernel, stride=1, padding=0):
    return nn.Conv2d(cin, cout, kernel, stride=stride, padding=padding, bias=True)


def _bn(channels):
    return nn.BatchNorm2d(channels, eps=1e-3)


class _Block(nn.Module):
    def __init__(self, cin, width, stride, projection):
        super().__init__()
        self.c1 = _conv(cin, width, 1, stride)
        self.b1 = _bn(width)
        self.c2 = _conv(width, width, 3, padding=1)
        self.b2 = _bn(width)
        self.c3 = _conv(width, width * 4, 1)
        self.b3 = _bn(width * 4)
        self.shortcut = nn.Sequential(_conv(cin, width * 4, 1, stride), _bn(width * 4)) if projection else nn.Identity()

    def forward(self, x):
        y = torch.relu(self.b1(self.c1(x)))
        y = torch.relu(self.b2(self.c2(y)))
        y = self.b3(self.c3(y))
        return torch.relu(y + self.shortcut(x))


class OldKerasResNet50(nn.Module):
    """Architecture and 318-array HDF5 mapping preserved from the tested probe."""
    def __init__(self):
        super().__init__()
        self.conv1 = _conv(3, 64, 7, 2, 3)
        self.bn1 = _bn(64)
        self.blocks = nn.ModuleDict()
        cin = 64
        for stage, width, count in [(2, 64, 3), (3, 128, 4), (4, 256, 6), (5, 512, 3)]:
            for index in range(count):
                label = str(stage) + chr(97 + index)
                self.blocks[label] = _Block(cin, width, 2 if stage > 2 and index == 0 else 1, index == 0)
                cin = width * 4

    def forward(self, x):
        x = torch.relu(self.bn1(self.conv1(x)))
        x = nn.functional.max_pool2d(x, 3, 2, padding=0)
        for block in self.blocks.values():
            x = block(x)
        if x.shape[-2:] != (7, 7):
            raise ValueError(f"Expected 7x7 final features; got {tuple(x.shape)}")
        return nn.functional.avg_pool2d(x, 7).flatten(1)

    def load_keras(self, path):
        loaded = []
        with h5py.File(path, "r") as file, torch.no_grad():
            def arrays(name):
                group = file[name]
                names = [n.decode() if isinstance(n, bytes) else n for n in group.attrs["weight_names"]]
                loaded.extend((name + "/" + n for n in names))
                return [np.asarray(group[n]) for n in names]

            def load_conv(module, name):
                weights, bias = arrays(name)
                module.weight.copy_(torch.from_numpy(weights.transpose(3, 2, 0, 1)))
                module.bias.copy_(torch.from_numpy(bias))

            def load_bn(module, name):
                gamma, beta, mean, variance = arrays(name)
                for tensor, array in [(module.weight, gamma), (module.bias, beta), (module.running_mean, mean), (module.running_var, variance)]:
                    tensor.copy_(torch.from_numpy(array))

            load_conv(self.conv1, "conv1")
            load_bn(self.bn1, "bn_conv1")
            for label, block in self.blocks.items():
                for number, suffix in [(1, "2a"), (2, "2b"), (3, "2c")]:
                    load_conv(getattr(block, "c" + str(number)), "res" + label + "_branch" + suffix)
                    load_bn(getattr(block, "b" + str(number)), "bn" + label + "_branch" + suffix)
                if isinstance(block.shortcut, nn.Sequential):
                    load_conv(block.shortcut[0], "res" + label + "_branch1")
                    load_bn(block.shortcut[1], "bn" + label + "_branch1")
            expected = sum(len(file[k].attrs.get("weight_names", [])) for k in file)
        if len(loaded) != expected or expected != 318:
            raise ValueError(f"Expected 318 candidate tensors, loaded {len(loaded)}/{expected}")
        return len(loaded)


def preprocess_rgb(images):
    """uint8 BHWC -> float32 BCHW, matching the tested PIL nearest resize.

    Preserve the historical ordering: subtract [103.939,116.779,123.68] from
    RGB FIRST, then reverse to BGR. It differs from modern Keras preprocessing.
    PIL is intentionally used because torch's legacy nearest mapping differs.
    """
    if isinstance(images, torch.Tensor):
        images = images.detach().cpu().numpy()
    images = np.asarray(images)
    if images.dtype != np.uint8 or images.ndim != 4 or images.shape[-1] != 3:
        raise ValueError("Expected uint8 RGB images shaped [B,H,W,3]")
    if not len(images):
        raise ValueError("Image batch must not be empty")
    means = np.array([103.939, 116.779, 123.68], dtype=np.float32)
    transformed = []
    for rgb in images:
        resized = Image.fromarray(rgb).resize((224, 224), Image.Resampling.NEAREST)
        x = (np.array(resized, dtype=np.float32) - means)[..., ::-1]
        transformed.append(np.ascontiguousarray(x.transpose(2, 0, 1)))
    return torch.from_numpy(np.stack(transformed))


class FrozenResNet50(nn.Module):
    """Always-frozen visual features; .train() also leaves every BN in eval mode.

    Construction defaults to CPU and never chooses a GPU implicitly. A caller
    can use ``FrozenResNet50(path).to(device)`` or the optional device argument.
    Forward accepts numpy or torch uint8 BHWC and returns [B,2048] on the weight
    device. Output has no gradient, and is safe as input to a trainable module.
    """
    def __init__(self, weight_path, device=None):
        super().__init__()
        self.weight_path = str(Path(weight_path).resolve())
        with open(self.weight_path, "rb") as file:
            digest = hashlib.file_digest(file, "md5").hexdigest()
        if digest != VISION_WEIGHT_MD5:
            raise ValueError(f"Historical candidate MD5 mismatch: {digest}")
        self.backbone = OldKerasResNet50()
        self.tensors_loaded = self.backbone.load_keras(self.weight_path)
        self.requires_grad_(False)
        self.eval()
        if device is not None:
            self.to(device)

    def train(self, mode=True):
        return super().train(False)

    @torch.no_grad()
    def forward(self, images):
        # Reinforce BN evaluation even if a caller toggled a child directly.
        self.backbone.eval()
        weight = self.backbone.conv1.weight
        x = preprocess_rgb(images).to(device=weight.device, dtype=weight.dtype)
        return self.backbone(x)
