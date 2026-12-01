import math
import os

import numpy as np
import torch
import torch.nn as nn
from sklearn.cluster import KMeans

WEIGHTS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "q4_weights.pt")
CONTEXT = 64  # given points on each side of gap
MAX_MISSING = 32
# mean and std (x, y) of the training set in deltas, measured in the notebook (Data Analysis)
COORD_MEAN = np.array([-3.70, 32.55], dtype=np.float32)  # wrist frame hand coordinates
COORD_STD = np.array([12.06, 16.05], dtype=np.float32)
OFFSET_MEAN = np.array([-0.11, 0.44], dtype=np.float32)  # gap offsets from straight line
OFFSET_STD = np.array([1.83, 3.29], dtype=np.float32)
NUM_SAMPLES = 50
NUM_COMPLETIONS = 5
SAMPLING_STEPS = 20

_model = None  # loaded once then reused


# delta = median distance between neighbouring given points
def estimate_delta(before: np.ndarray, after: np.ndarray) -> float:
    steps = np.concatenate([np.linalg.norm(np.diff(before, axis=0), axis=1),
                            np.linalg.norm(np.diff(after, axis=0), axis=1)])
    return float(np.median(steps))


# wrist frame: origin halfway between the two wrist points, wrist along the x axis, 1 unit = 1 delta
def find_frame(before: np.ndarray, after: np.ndarray, rotate: bool = True) -> tuple:
    first, last = before[0], after[-1]
    centre = (first + last) / 2
    angle = math.atan2(last[1] - first[1], last[0] - first[0]) if rotate else 0.0
    return centre, angle, estimate_delta(before, after)


def to_frame(points: np.ndarray, frame: tuple) -> np.ndarray:
    centre, angle, delta = frame
    rotation = np.array([[math.cos(angle), math.sin(angle)],
                         [-math.sin(angle), math.cos(angle)]])  # rotates by -angle
    return ((points - centre) @ rotation.T / delta).astype(np.float32)


def from_frame(points: np.ndarray, frame: tuple) -> np.ndarray:
    centre, angle, delta = frame
    rotation = np.array([[math.cos(angle), -math.sin(angle)],
                         [math.sin(angle), math.cos(angle)]])
    return (points * delta) @ rotation.T + centre


# one problem (already in the wrist frame) -> 4 x 160 network input and the straight line across the gap
# channels: x, y (given points, straight line in the gap, 0 for padding), given mask, gap mask
def make_sequence(before: np.ndarray, after: np.ndarray, n_missing: int) -> tuple:
    sequence = np.zeros((4, 2 * CONTEXT + MAX_MISSING), dtype=np.float32)
    before, after = before[-CONTEXT:], after[:CONTEXT]
    fraction = np.arange(1, n_missing + 1)[:, None] / (n_missing + 1)
    line = (before[-1] + fraction * (after[0] - before[-1])).astype(np.float32)

    gap_start, gap_end = CONTEXT, CONTEXT + n_missing  # the gap always starts at position 64
    sequence[0:2, gap_start - len(before):gap_start] = ((before - COORD_MEAN) / COORD_STD).T
    sequence[0:2, gap_start:gap_end] = ((line - COORD_MEAN) / COORD_STD).T
    sequence[0:2, gap_end:gap_end + len(after)] = ((after - COORD_MEAN) / COORD_STD).T
    sequence[2, gap_start - len(before):gap_start] = 1
    sequence[2, gap_end:gap_end + len(after)] = 1
    sequence[3, gap_start:gap_end] = 1
    return sequence, line

def timestep_embedding(t: torch.Tensor, dim: int = 64) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(1000.0) * torch.arange(half, device=t.device) / half)
    angles = t[:, None].float() * freqs[None]
    return torch.cat([angles.sin(), angles.cos()], dim=1)


class ResidualBlock(nn.Module):

    def __init__(self, channels: int, embedding_dim: int, dilation: int):
        super().__init__()

        self.conv_block1 = nn.Sequential(
            nn.GroupNorm(8, channels),
            nn.SiLU(),
            nn.Conv1d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation)
        )
        self.time_layer = nn.Linear(embedding_dim, channels)
        self.conv_block2 = nn.Sequential(
            nn.GroupNorm(8, channels),
            nn.SiLU(),
            nn.Conv1d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation)
        )

    def forward(self, x: torch.Tensor, embedding: torch.Tensor) -> torch.Tensor:
        h = self.conv_block1(x)
        h = h + self.time_layer(embedding)[:, :, None]  # add the time at every position
        return x + self.conv_block2(h)


class HandCompleter(nn.Module):

    def __init__(self, channels: int = 128, embedding_dim: int = 128,
                 dilations: tuple = (1, 2, 4, 8, 16, 32, 64, 1, 2, 4, 8, 16, 32, 64)):
        super().__init__()

        self.time_mlp = nn.Sequential(
            nn.Linear(64, embedding_dim),
            nn.SiLU(),
            nn.Linear(embedding_dim, embedding_dim)
        )
        self.input_layer = nn.Conv1d(6, channels, kernel_size=3, padding=1)
        self.hidden_layers = nn.ModuleList([ResidualBlock(channels, embedding_dim, d) for d in dilations])
        self.output_layer = nn.Sequential(
            nn.GroupNorm(8, channels),
            nn.SiLU(),
            nn.Conv1d(channels, 2, kernel_size=3, padding=1)
        )
        # untrained network predicts 0
        nn.init.zeros_(self.output_layer[-1].weight)
        nn.init.zeros_(self.output_layer[-1].bias)

    # sequence: B x 4 x 160, noisy: B x 2 x 160 (0 outside the gap), t: (B) between 0 and 1
    def forward(self, sequence: torch.Tensor, noisy: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        embedding = self.time_mlp(timestep_embedding(200 * t))
        x = self.input_layer(torch.cat([sequence, noisy], dim=1))
        for block in self.hidden_layers:
            x = block(x, embedding)
        return self.output_layer(x)  # B x 2 x 160 velocity


# flow matching: start from noise (t = 1) and follow the velocity back to no noise (t = 0)
@torch.inference_mode()
def sample_offsets(model: nn.Module, sequences: torch.Tensor, steps: int = SAMPLING_STEPS,
                   generator: torch.Generator = None) -> torch.Tensor:
    gap_mask = sequences[:, 3:4]
    x = torch.randn(sequences.shape[0], 2, sequences.shape[2], device=sequences.device, generator=generator) * gap_mask
    for k in range(steps, 0, -1):
        t = torch.full((sequences.shape[0],), k / steps, device=sequences.device)
        x = (x - model(sequences, x, t) / steps) * gap_mask
    return x


# groups samples into 5 clusters and returns the centre (average of its samples) of each
def choose_completions(samples: np.ndarray, seed: int = 0) -> np.ndarray:
    kmeans = KMeans(NUM_COMPLETIONS, n_init=3, random_state=seed).fit(samples.reshape(len(samples), -1))
    return kmeans.cluster_centers_.reshape(NUM_COMPLETIONS, -1, 2)


def load_model(device: torch.device) -> nn.Module:
    global _model
    if _model is None:
        _model = HandCompleter()
        # weights are saved in float16 so convert them back
        state_dict = torch.load(WEIGHTS_PATH, map_location="cpu", weights_only=True)
        _model.load_state_dict({name: w.float() for name, w in state_dict.items()})
    return _model.to(device).eval()


@torch.inference_mode()
def complete_problems(model: nn.Module, before: list, after: list, n_missing: list, num_samples: int = NUM_SAMPLES,
                      choose: bool = True, rotate: bool = True, seed: int = 0) -> list:
    model.eval()
    device = next(model.parameters()).device
    sequences, lines, frames = [], [], []
    for before_b, after_b, n in zip(before, after, n_missing):
        frame = find_frame(before_b, after_b, rotate)
        sequence, line = make_sequence(to_frame(before_b, frame), to_frame(after_b, frame), n)
        sequences.append(sequence)
        lines.append(line)
        frames.append(frame)
    sequences = torch.from_numpy(np.stack(sequences))

    generator = torch.Generator(device=device).manual_seed(seed)
    completions = []
    for start in range(0, len(sequences), 100):
        batch = sequences[start:start + 100].to(device)
        offsets = sample_offsets(model, batch.repeat_interleave(num_samples, dim=0), generator=generator)
        offsets = offsets.view(len(batch), num_samples, 2, -1).cpu().numpy()
        for j in range(len(batch)):
            i = start + j
            gap = offsets[j, :, :, CONTEXT:CONTEXT + n_missing[i]].transpose(0, 2, 1)  # samples x n x 2
            samples = lines[i] + OFFSET_MEAN + OFFSET_STD * gap
            if choose:
                samples = choose_completions(samples)
            completions.append(from_frame(samples, frames[i]))
    return completions  # list of (5 x n x 2) arrays in the input coordinates


def complete(before: torch.Tensor, n_before: torch.Tensor, after: torch.Tensor, n_after: torch.Tensor,
             n_missing: torch.Tensor) -> torch.Tensor:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(device)
    before_list = [before[b, :n_before[b]].cpu().double().numpy() for b in range(len(before))]
    after_list = [after[b, :n_after[b]].cpu().double().numpy() for b in range(len(after))]
    n_list = [int(n) for n in n_missing]

    completions = complete_problems(model, before_list, after_list, n_list)
    samples = torch.zeros(len(before), NUM_COMPLETIONS, MAX_MISSING, 2)
    for b, completion in enumerate(completions):
        samples[b, :, :n_list[b]] = torch.from_numpy(completion).float()
    return samples.to(before.device)  # B x 5 x 32 x 2
