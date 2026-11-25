import os

import torch
import torch.nn as nn
import torch.nn.functional as F

WEIGHTS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "q3_weights.pt")
NUM_CLASSES = 6  # background + 5 objects
WIDTHS = (32, 64, 128, 160)

_model = None  # loaded once then reused


class ResidualBlock(nn.Module):

    def __init__(self, input_channels: int, output_channels: int, stride: int = 1):
        super().__init__()

        self.conv_block = nn.Sequential(
            nn.Conv2d(input_channels, output_channels, kernel_size=3, padding=1, stride=stride, bias=False),
            nn.BatchNorm2d(output_channels),
            nn.ReLU(),
            nn.Conv2d(output_channels, output_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(output_channels)
        )

        self.residual = nn.Identity()
        if stride != 1 or input_channels != output_channels:
            self.residual = nn.Sequential(
                nn.Conv2d(input_channels, output_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(output_channels)
            )

        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.conv_block(x) + self.residual(x))


class SceneSegmenter(nn.Module):

    def __init__(self, widths: tuple = WIDTHS, num_classes: int = NUM_CLASSES):
        super().__init__()

        self.input_layer = nn.Sequential(
            nn.Conv2d(3, widths[0], kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(widths[0]),
            nn.ReLU()
        )

        # contracting part halving in size (64 -> 32 -> 16 -> 8)
        self.down_blocks = nn.ModuleList()
        channels = widths[0]
        for i, width in enumerate(widths):
            self.down_blocks.append(ResidualBlock(channels, width, stride=1 if i == 0 else 2))
            channels = width

        # expansive part upsampling then joining with the contracting output of the same size
        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")
        self.up_blocks = nn.ModuleList()
        for width in reversed(widths[:-1]):
            self.up_blocks.append(ResidualBlock(channels + width, width))
            channels = width

        self.output_layer = nn.Conv2d(channels, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_layer(x)
        skips = []
        for block in self.down_blocks:
            x = block(x)
            skips.append(x)
        skips.pop()  # smallest output has nothing to join with
        for block in self.up_blocks:
            x = block(torch.cat([self.upsample(x), skips.pop()], dim=1))
        return self.output_layer(x)  # B x 6 x 64 x 64


# cancels brightness and contrast changes
def standardise(images: torch.Tensor) -> torch.Tensor:
    mean = images.mean(dim=(1, 2, 3), keepdim=True)
    std = images.std(dim=(1, 2, 3), keepdim=True)
    return (images - mean) / (std + 1e-3)


# TTA: average over the 8 rotations and flips
def predict_with_augmentation(model: nn.Module, images: torch.Tensor) -> torch.Tensor:
    probabilities = 0
    for k in range(4):
        rotated = torch.rot90(images, k, dims=(2, 3))
        probabilities += torch.rot90(F.softmax(model(rotated), dim=1), -k, dims=(2, 3))
        flipped_probabilities = torch.flip(F.softmax(model(torch.flip(rotated, dims=[3])), dim=1), dims=[3])
        probabilities += torch.rot90(flipped_probabilities, -k, dims=(2, 3))
    return probabilities / 8


def load_model(device: torch.device) -> nn.Module:
    global _model
    if _model is None:
        _model = SceneSegmenter()
        # weights are saved in float16 so convert them back
        state_dict = torch.load(WEIGHTS_PATH, map_location="cpu", weights_only=True)
        _model.load_state_dict({name: w.float() if w.is_floating_point() else w for name, w in state_dict.items()})
    return _model.to(device)


@torch.inference_mode()
def predict_probabilities(images: torch.Tensor, model: nn.Module = None) -> torch.Tensor:
    if model is None:
        model = load_model(images.device)
    model.eval()
    images = standardise(images.float())
    return torch.cat([predict_with_augmentation(model, batch) for batch in images.split(100)])  # B x 6 x 64 x 64


def predict(images: torch.Tensor) -> torch.Tensor:
    _, masks = torch.max(predict_probabilities(images), 1)
    return masks  # B x 64 x 64
