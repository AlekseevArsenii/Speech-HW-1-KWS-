import argparse
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import pandas as pd
import torch
import torch.nn.functional as F
import torchaudio
import torchaudio.functional as AF
from torch import Tensor
from torch.utils.data import DataLoader, Dataset
from torchaudio import transforms as T


def pad_or_trim(waveform: Tensor, target_num_samples: int) -> Tensor:
    num_samples = waveform.shape[1]
    if num_samples > target_num_samples:
        start = (num_samples - target_num_samples) // 2
        waveform = waveform[:, start : start + target_num_samples]
    elif num_samples < target_num_samples:
        pad_right = target_num_samples - num_samples
        waveform = torch.nn.functional.pad(waveform, (0, pad_right))
    return waveform


class SpecScaler(torch.nn.Module):
    def __init__(self, mean: Tensor, std: Tensor):
        super().__init__()
        self.register_buffer("mean", mean.view(-1, 1))
        self.register_buffer("std", std.view(-1, 1))

    def forward(self, spectrogram: Tensor) -> Tensor:
        return (spectrogram - self.mean) / (self.std + 1e-5)


class InferenceDataset(Dataset):
    def __init__(
        self,
        manifest_path: Path,
        sample_rate: int,
        target_num_samples: int,
        mel_kwargs: Dict,
        spec_scaler: SpecScaler,
    ):
        super().__init__()
        self.manifest = pd.read_csv(manifest_path)
        parent_dir = manifest_path.parent
        self.ids: List[int] = (
            self.manifest["id"].tolist()
            if "id" in self.manifest.columns
            else list(range(len(self.manifest)))
        )
        self.wav_files = [
            (parent_dir / rel_path).resolve() for rel_path in self.manifest["path"]
        ]
        self.sample_rate = sample_rate
        self.target_num_samples = target_num_samples
        self.mel_transform = torch.nn.Sequential(
            T.MelSpectrogram(sample_rate=sample_rate, **mel_kwargs),
            T.AmplitudeToDB(top_db=80.0),
        )
        self.spec_scaler = spec_scaler

    def __len__(self) -> int:
        return len(self.wav_files)

    def __getitem__(self, index: int) -> Tuple[int, Tensor]:
        wav_path = self.wav_files[index]
        waveform, sr = torchaudio.load(wav_path)
        waveform = waveform.float()
        if waveform.size(0) > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        if sr != self.sample_rate:
            waveform = AF.resample(waveform, sr, self.sample_rate)
        waveform = pad_or_trim(waveform, self.target_num_samples)
        spectrogram = self.mel_transform(waveform).squeeze(0)
        spectrogram = self.spec_scaler(spectrogram)
        return self.ids[index], spectrogram


def collate_fn(batch: List[Tuple[int, Tensor]]) -> Tuple[Tensor, Tensor]:
    ids, specs = zip(*batch)
    ids_tensor = torch.tensor(ids, dtype=torch.long)
    spec_tensor = torch.stack(specs, dim=0)
    return ids_tensor, spec_tensor


class SeparableConvBlock(torch.nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int, reduction: int = 4):
        super().__init__()
        padding = kernel_size // 2
        self.depthwise = torch.nn.Conv1d(
            in_channels=in_channels,
            out_channels=in_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=in_channels,
            bias=False,
        )
        self.pointwise = torch.nn.Conv1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=1,
            bias=False,
        )
        self.bn = torch.nn.BatchNorm1d(out_channels)
        self.act = torch.nn.SiLU(inplace=True)
        squeeze_channels = max(out_channels // reduction, 4)
        self.se = torch.nn.Sequential(
            torch.nn.AdaptiveAvgPool1d(1),
            torch.nn.Conv1d(out_channels, squeeze_channels, kernel_size=1),
            torch.nn.SiLU(inplace=True),
            torch.nn.Conv1d(squeeze_channels, out_channels, kernel_size=1),
            torch.nn.Sigmoid(),
        )

    def forward(self, x: Tensor) -> Tensor:
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        x = self.act(x)
        scale = self.se(x)
        return x * scale


class KeywordNet(torch.nn.Module):
    def __init__(self, n_mels: int, n_classes: int, hidden: int = 32):
        super().__init__()
        self.stem = torch.nn.Sequential(
            torch.nn.Conv1d(n_mels, 32, kernel_size=3, stride=1, padding=1, bias=False),
            torch.nn.BatchNorm1d(32),
            torch.nn.SiLU(inplace=True),
        )
        self.blocks = torch.nn.Sequential(
            SeparableConvBlock(32, 48, kernel_size=5, stride=2),
            SeparableConvBlock(48, 64, kernel_size=5, stride=2),
            SeparableConvBlock(64, 80, kernel_size=3, stride=2),
        )
        self.head = torch.nn.Sequential(
            torch.nn.AdaptiveAvgPool1d(1),
            torch.nn.Flatten(),
            torch.nn.Linear(80, hidden, bias=False),
            torch.nn.BatchNorm1d(hidden),
            torch.nn.SiLU(inplace=True),
            torch.nn.Dropout(p=0.2),
            torch.nn.Linear(hidden, n_classes),
        )

    def forward(self, x: Tensor) -> Tensor:
        x = self.stem(x)
        x = self.blocks(x)
        return self.head(x)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate submission for keyword spotting")
    parser.add_argument("--test_csv", type=str, required=True, help="Path to test manifest CSV")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to trained model checkpoint")
    parser.add_argument("--output_csv", type=str, default="submit.csv", help="Path to submission CSV")
    parser.add_argument("--cmvn_mean", type=str, required=True, help="Path to cmvn_mean.pt from training")
    parser.add_argument("--cmvn_std", type=str, required=True, help="Path to cmvn_std.pt from training")
    parser.add_argument("--sample_rate", type=int, default=16_000)
    parser.add_argument("--duration", type=float, default=1.5)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(Path(args.checkpoint), map_location=device)
    idx_to_keyword: Sequence[str] = checkpoint["idx_to_keyword"]
    n_classes = len(idx_to_keyword)
    n_mels = 40

    model = KeywordNet(n_mels=n_mels, n_classes=n_classes)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()

    mean = torch.load(args.cmvn_mean, map_location=device).float().cpu()
    std = torch.load(args.cmvn_std, map_location=device).float().cpu()
    spec_scaler = SpecScaler(mean, std)

    sample_rate = args.sample_rate
    target_num_samples = int(sample_rate * args.duration)
    mel_kwargs = {
        "n_fft": 640,
        "hop_length": 160,
        "n_mels": n_mels,
        "win_length": 640,
        "f_min": 20.0,
        "f_max": sample_rate / 2.0,
        "center": True,
        "power": 2.0,
        "pad_mode": "reflect",
    }

    dataset = InferenceDataset(
        manifest_path=Path(args.test_csv).resolve(),
        sample_rate=sample_rate,
        target_num_samples=target_num_samples,
        mel_kwargs=mel_kwargs,
        spec_scaler=spec_scaler,
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=collate_fn,
    )

    all_ids: List[int] = []
    all_preds: List[str] = []

    with torch.no_grad():
        for ids, specs in loader:
            specs = specs.to(device, non_blocking=True)
            logits = model(specs)
            probs = F.softmax(logits, dim=1)
            predictions = probs.argmax(dim=1).cpu().tolist()
            all_ids.extend(ids.tolist())
            all_preds.extend([idx_to_keyword[idx] for idx in predictions])

    submission = pd.DataFrame({"index": all_ids, "label": all_preds})
    submission = submission.sort_values("index").reset_index(drop=True)
    submission.to_csv(args.output_csv, index=False)
    print(f"Submission saved to {args.output_csv}")


if __name__ == "__main__":
    main()