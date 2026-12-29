"""Shared models and full-frame preprocessing for the hackathon demo and comparison."""

from pathlib import Path
from pickle import UnpicklingError

import cv2
import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parent
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BASELINE_WEIGHTS = ROOT / "deepfake_resnet18_t4.pth"
TEMPORAL_WEIGHTS = ROOT / "temporal_deepfake_detector_best.pth"
FRAME_COUNT = 8
TRANSFORM = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]
)


class BaselineResNet(nn.Module):
    """Classify individual frames with the two-class ResNet18 head."""

    def __init__(self):
        super().__init__()
        self.model = models.resnet18(weights=None)
        self.model.fc = nn.Sequential(nn.Dropout(0.5), nn.Linear(self.model.fc.in_features, 2))

    def forward(self, frames):
        return self.model(frames)


class AdvancedDeepfakeDetector(nn.Module):
    """ResNet18 frame features followed by a BiLSTM and a Transformer encoder."""

    def __init__(self, num_frames=FRAME_COUNT, hidden_size=256, num_layers=2):
        super().__init__()
        self.num_frames = num_frames
        resnet = models.resnet18(weights=None)
        self.feature_extractor = nn.Sequential(*list(resnet.children())[:-1])
        self.lstm = nn.LSTM(
            input_size=512,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.3,
        )
        width = hidden_size * 2
        layer = nn.TransformerEncoderLayer(
            d_model=width,
            nhead=8,
            dim_feedforward=512,
            dropout=0.4,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=1)
        self.classifier = nn.Sequential(
            nn.Linear(width, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 2),
        )

    def forward(self, clips):
        if clips.size(1) != self.num_frames:
            raise ValueError(f"Expected {self.num_frames} frames per video.")
        features = [self.feature_extractor(frame).flatten(1) for frame in clips.unbind(1)]
        sequence, _ = self.lstm(torch.stack(features, dim=1))
        return self.classifier(self.transformer(sequence).mean(dim=1))


def load_detector(path, *, temporal=False, device=DEVICE):
    """Accept the original plain ResNet18 and wrapped comparison checkpoints."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {path}")
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except (UnpicklingError, EOFError, IndexError, KeyError, TypeError) as error:
        raise ValueError(f"Cannot decode checkpoint {path.name}.") from error
    if isinstance(state, dict):
        state = state.get("state_dict", state)
    if not isinstance(state, dict):
        raise TypeError(f"Expected a PyTorch state dictionary in {path.name}.")
    model = AdvancedDeepfakeDetector() if temporal else BaselineResNet()
    if not temporal and "fc.weight" in state:
        # The original Gradio script used a bare Linear head. Dropout is off at inference.
        state = {"model." + k.replace("fc.", "fc.1.", 1): v for k, v in state.items()}
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as error:
        raise ValueError(f"{path.name} does not match {type(model).__name__}.") from error
    return model.eval().to(device)


def extract_frames(path, *, device=DEVICE):
    """Read eight evenly spaced frames and return their indices and NCHW tensor."""
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError("Cannot open the video.")
        count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if not np.isfinite(count) or count < 1:
            raise ValueError("The video has no readable frame count.")
        indices = np.linspace(0, int(count) - 1, FRAME_COUNT, dtype=int).tolist()
        frames = []
        for index in indices:
            if not cap.set(cv2.CAP_PROP_POS_FRAMES, index):
                raise ValueError(f"Cannot seek to frame {index}.")
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"Cannot decode frame {index}.")
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(TRANSFORM(Image.fromarray(rgb)))
    except cv2.error as error:
        raise ValueError("OpenCV could not decode the video.") from error
    finally:
        cap.release()
    return indices, torch.stack(frames).to(device)


@torch.inference_mode()
def fake_scores(model, batch):
    """Return the class-1 softmax score for each frame or clip in the batch."""
    scores = model(batch).softmax(dim=1)[:, 1]
    if not torch.isfinite(scores).all():
        raise ValueError("The model produced an invalid score.")
    return scores.tolist()
