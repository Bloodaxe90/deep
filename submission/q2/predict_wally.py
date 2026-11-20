import os

import torch
import torch.nn as nn

WEIGHTS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "q2_weights.pt")
IMAGE_SIZE = 256
GRID_SIZE = 16  # the network downsamples by 16
CELL_SIZE = IMAGE_SIZE // GRID_SIZE  # each cell is 16 x 16 pixels
MEAN_WIDTH, MEAN_HEIGHT = 58.0, 64.0  # typical target box size in the training scenes
WIDTHS = (32, 64, 128, 192)
BLOCKS = (1, 2, 2, 2)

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


class WallyFinder(nn.Module):

    def __init__(self, widths: tuple = WIDTHS, blocks: tuple = BLOCKS):
        super().__init__()

        self.input_layer = nn.Sequential(
            nn.Conv2d(3, widths[0], kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(widths[0]),
            nn.ReLU()
        )

        hidden_layers = []
        channels = widths[0]
        for stage, (width, num_blocks) in enumerate(zip(widths, blocks)):
            for i in range(num_blocks):
                stride = 2 if i == 0 and stage > 0 else 1
                hidden_layers.append(ResidualBlock(channels, width, stride))
                channels = width
        self.hidden_layers = nn.Sequential(*hidden_layers)

        # per grid cell: will present score, centre offset x in cell, center offset y in cell, log width, log height
        self.output_layer = nn.Conv2d(channels, 5, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.output_layer(self.hidden_layers(self.input_layer(x)))  # B x 5 x 16 x 16


# cancels brightness and contrast differences
def standardise(images: torch.Tensor) -> torch.Tensor:
    mean = images.mean(dim=(1, 2, 3), keepdim=True)
    std = images.std(dim=(1, 2, 3), keepdim=True)
    return (images - mean) / (std + 1e-3)


def decode(output: torch.Tensor) -> torch.Tensor:
    batch_size = output.shape[0]
    # score of the best cell above 0 means it beats absent (which is a fixed 0)
    score, best_cell = output[:, 0].flatten(1).max(1)
    box = output.flatten(2)[torch.arange(batch_size), 1:, best_cell]
    row, column = best_cell // GRID_SIZE, best_cell % GRID_SIZE
    cx = (column + torch.sigmoid(box[:, 0])) * CELL_SIZE
    cy = (row + torch.sigmoid(box[:, 1])) * CELL_SIZE
    w = MEAN_WIDTH * torch.exp(box[:, 2])
    h = MEAN_HEIGHT * torch.exp(box[:, 3])
    return torch.stack([score, cx, cy, w, h], 1)


# TTA: average the score grids of the scene and its mirror
def predict_with_augmentation(model: nn.Module, images: torch.Tensor) -> torch.Tensor:
    output = model(images)
    flipped_scores = torch.flip(model(torch.flip(images, dims=[3]))[:, 0], dims=[2])
    output[:, 0] = (output[:, 0] + flipped_scores) / 2
    return decode(output)


def load_model(device: torch.device) -> nn.Module:
    global _model
    if _model is None:
        _model = WallyFinder()
        # weights are saved in float16 so convert them back
        state_dict = torch.load(WEIGHTS_PATH, map_location="cpu", weights_only=True)
        _model.load_state_dict({name: w.float() if w.is_floating_point() else w for name, w in state_dict.items()})
    return _model.to(device)


@torch.inference_mode()
def predict(images: torch.Tensor, model: nn.Module = None) -> torch.Tensor:
    if model is None:
        model = load_model(images.device)
    model.eval()
    images = standardise(images.float())
    return torch.cat([predict_with_augmentation(model, batch) for batch in images.split(100)])  # B x 5
