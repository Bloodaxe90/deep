import os

import torch
import torch.nn as nn
import torch.nn.functional as F

WEIGHTS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "q1_weights.pt")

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


class ShapeClassifier(nn.Module):

    def __init__(self, num_classes: int = 10):
        super().__init__()

        self.input_layer = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )

        self.hidden_layers = nn.Sequential(
            ResidualBlock(32, 32),
            ResidualBlock(32, 64, stride=2),
            ResidualBlock(64, 128, stride=2),
            ResidualBlock(128, 128)
        )

        # global average pooling then one score per class
        self.output_layer = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(128, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.output_layer(self.hidden_layers(self.input_layer(x)))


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
        probabilities += F.softmax(model(rotated), dim=1)
        probabilities += F.softmax(model(torch.flip(rotated, dims=[3])), dim=1)
    return probabilities / 8


def load_model(device: torch.device) -> nn.Module:
    global _model
    if _model is None:
        _model = ShapeClassifier()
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
    return torch.cat([predict_with_augmentation(model, batch) for batch in images.split(1024)])


def predict(images: torch.Tensor) -> torch.Tensor:
    _, labels = torch.max(predict_probabilities(images), 1)
    return labels.unsqueeze(1)  # B x 1
