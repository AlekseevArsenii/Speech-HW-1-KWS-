import argparse
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torchaudio
import torchaudio.functional as AF
from torch import Tensor
from torch.utils.data import DataLoader, Dataset
from torchaudio import transforms as T


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def pad_or_trim(
    waveform: Tensor,
    target_num_samples: int,
    random_shift: bool = False,
) -> Tensor:
    num_samples = waveform.shape[1]
    if num_samples > target_num_samples:
        max_offset = num_samples - target_num_samples
        if random_shift:
            start = random.randint(0, max_offset)
        else:
            start = max_offset // 2
        waveform = waveform[:, start : start + target_num_samples]
    elif num_samples < target_num_samples:
        pad_right = target_num_samples - num_samples
        waveform = F.pad(waveform, (0, pad_right))
    return waveform


class AudioAugmentations(torch.nn.Module):
    def __init__(
        self,
        sample_rate: int,
        target_num_samples: int,
        train: bool = True,
        max_time_shift: float = 0.1,
        gain_db: float = 6.0,
        noise_std: float = 0.01,
    ):
        super().__init__()
        self.sample_rate = sample_rate
        self.target_num_samples = target_num_samples
        self.train = train
        self.max_time_shift = max_time_shift
        self.gain_db = gain_db
        self.noise_std = noise_std

    def forward(self, waveform: Tensor) -> Tensor:
        waveform = pad_or_trim(
            waveform,
            self.target_num_samples,
            random_shift=self.train,
        )
        if not self.train:
            return waveform

        if random.random() < 0.8:
            gain = 10.0 ** (random.uniform(-self.gain_db, self.gain_db) / 20.0)
            waveform = waveform * gain

        if random.random() < 0.5:
            shift = int(
                random.uniform(-self.max_time_shift, self.max_time_shift)
                * self.sample_rate
            )
            waveform = torch.roll(waveform, shifts=shift, dims=-1)

        if random.random() < 0.5:
            noise = torch.randn_like(waveform) * self.noise_std
            waveform = waveform + noise

        return waveform.clamp_(-1.0, 1.0)


class SpecAugment:
    def __init__(
        self,
        freq_mask_param: int = 8,
        time_mask_param: int = 24,
        num_freq_masks: int = 2,
        num_time_masks: int = 2,
    ):
        self.freq_mask_param = freq_mask_param
        self.time_mask_param = time_mask_param
        self.num_freq_masks = num_freq_masks
        self.num_time_masks = num_time_masks

    def __call__(self, spec: Tensor) -> Tensor:
        augmented = spec.clone()
        num_mels, num_frames = augmented.shape
        mean_val = augmented.mean()
        for _ in range(self.num_freq_masks):
            freq_width = random.randint(0, self.freq_mask_param)
            if freq_width <= 0 or freq_width >= num_mels:
                continue
            f0 = random.randint(0, num_mels - freq_width)
            augmented[f0 : f0 + freq_width, :] = mean_val
        for _ in range(self.num_time_masks):
            time_width = random.randint(0, self.time_mask_param)
            if time_width <= 0 or time_width >= num_frames:
                continue
            t0 = random.randint(0, num_frames - time_width)
            augmented[:, t0 : t0 + time_width] = mean_val
        return augmented


class SpecScaler(torch.nn.Module):
    def __init__(self, mean: Tensor, std: Tensor):
        super().__init__()
        self.register_buffer("mean", mean.view(-1, 1))
        self.register_buffer("std", std.view(-1, 1))

    def forward(self, spectrogram: Tensor) -> Tensor:
        return (spectrogram - self.mean) / (self.std + 1e-5)


class SpotterDataset(Dataset):
    def __init__(
        self,
        manifest_path: Path,
        idx_to_keyword: Sequence[str],
        sample_rate: int,
        target_num_samples: int,
        mel_kwargs: Dict,
        spec_scaler: SpecScaler,
        is_train: bool = True,
    ):
        super().__init__()
        manifest = pd.read_csv(manifest_path)
        parent_dir = manifest_path.parent
        self.ids: List[int] = (
            manifest["id"].tolist()
            if "id" in manifest.columns
            else list(range(len(manifest)))
        )
        self.wav_files: List[Path] = [
            (parent_dir / rel_path).resolve() for rel_path in manifest["path"]
        ]
        keyword_to_idx = {kw: i for i, kw in enumerate(idx_to_keyword)}
        self.labels: List[int] = (
            [-1] * len(manifest)
            if "label" not in manifest.columns
            else [keyword_to_idx[label] for label in manifest["label"]]
        )

        self.sample_rate = sample_rate
        self.target_num_samples = target_num_samples
        self.audio_aug = AudioAugmentations(
            sample_rate=sample_rate,
            target_num_samples=target_num_samples,
            train=is_train,
        )
        self.mel_transform = torch.nn.Sequential(
            T.MelSpectrogram(sample_rate=sample_rate, **mel_kwargs),
            T.AmplitudeToDB(top_db=80.0),
        )
        self.spec_scaler = spec_scaler
        self.spec_augment = SpecAugment() if is_train else None
        self.is_train = is_train

    def __len__(self) -> int:
        return len(self.wav_files)

    def __getitem__(self, index: int) -> Tuple[int, Tensor, int]:
        wav_path = self.wav_files[index]
        waveform, sr = torchaudio.load(wav_path)
        waveform = waveform.float()
        if waveform.size(0) > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        if sr != self.sample_rate:
            waveform = AF.resample(waveform, sr, self.sample_rate)

        waveform = self.audio_aug(waveform)
        spectrogram = self.mel_transform(waveform).squeeze(0)
        spectrogram = self.spec_scaler(spectrogram)
        if self.spec_augment is not None:
            spectrogram = self.spec_augment(spectrogram)

        return self.ids[index], spectrogram, self.labels[index]


def collate_fn(
    batch: List[Tuple[int, Tensor, int]]
) -> Tuple[Tensor, Tensor, Tensor]:
    ids, specs, labels = zip(*batch)
    ids_tensor = torch.tensor(ids, dtype=torch.long)
    spec_tensor = torch.stack(specs, dim=0)
    label_tensor = torch.tensor(labels, dtype=torch.long)
    return ids_tensor, spec_tensor, label_tensor


class SeparableConvBlock(torch.nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
        reduction: int = 4,
    ):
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


def compute_normalization_stats(
    manifest_path: Path,
    sample_rate: int,
    target_num_samples: int,
    mel_kwargs: Dict,
) -> Tuple[Tensor, Tensor]:
    df = pd.read_csv(manifest_path)
    parent_dir = manifest_path.parent
    mel_transform = T.MelSpectrogram(sample_rate=sample_rate, **mel_kwargs)
    amp_to_db = T.AmplitudeToDB(top_db=80.0)

    sum_spec = None
    sum_square_spec = None
    total_frames = 0

    for rel_path in df["path"]:
        wav_path = (parent_dir / rel_path).resolve()
        waveform, sr = torchaudio.load(wav_path)
        waveform = waveform.float()
        if waveform.size(0) > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        if sr != sample_rate:
            waveform = AF.resample(waveform, sr, sample_rate)
        waveform = pad_or_trim(waveform, target_num_samples, random_shift=False)

        spec = mel_transform(waveform).squeeze(0)
        spec = amp_to_db(spec)

        if sum_spec is None:
            sum_spec = torch.zeros(spec.size(0))
            sum_square_spec = torch.zeros(spec.size(0))

        sum_spec += spec.sum(dim=1)
        sum_square_spec += (spec ** 2).sum(dim=1)
        total_frames += spec.size(1)

    mean = sum_spec / total_frames
    var = sum_square_spec / total_frames - mean**2
    std = torch.sqrt(torch.clamp(var, min=1e-4))
    return mean.float(), std.float()


def compute_class_weights(
    manifest_path: Path,
    idx_to_keyword: Sequence[str],
) -> Tensor:
    df = pd.read_csv(manifest_path)
    counts = df["label"].value_counts()
    total = float(counts.sum())
    weights = []
    for keyword in idx_to_keyword:
        count = counts.get(keyword, 1)
        weights.append(total / (len(idx_to_keyword) * count))
    weights_tensor = torch.tensor(weights, dtype=torch.float32)
    return weights_tensor / weights_tensor.sum() * len(weights_tensor)


def apply_mixup(
    inputs: Tensor,
    targets: Tensor,
    alpha: float,
) -> Tuple[Tensor, Tensor, Tensor, float]:
    if alpha <= 0.0 or inputs.size(0) < 2:
        return inputs, targets, targets, 1.0
    beta_dist = torch.distributions.Beta(alpha, alpha)
    lam = beta_dist.sample().item()
    lam = max(lam, 1.0 - lam)
    indices = torch.randperm(inputs.size(0), device=inputs.device)
    mixed_inputs = lam * inputs + (1.0 - lam) * inputs[indices]
    targets_a = targets
    targets_b = targets[indices]
    return mixed_inputs, targets_a, targets_b, lam


def train_one_epoch(
    model: KeywordNet,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler],
    scaler: torch.cuda.amp.GradScaler,
    criterion: torch.nn.Module,
    device: torch.device,
    mixup_alpha: float,
    max_grad_norm: float,
) -> Dict[str, float]:
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for _, specs, labels in loader:
        specs = specs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        use_mixup = mixup_alpha > 0.0
        if use_mixup:
            inputs, targets_a, targets_b, lam = apply_mixup(
                specs,
                labels,
                mixup_alpha,
            )
        else:
            inputs = specs
            targets_a = labels
            targets_b = labels
            lam = 1.0

        with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
            outputs = model(inputs)
            loss = lam * criterion(outputs, targets_a) + (1.0 - lam) * criterion(
                outputs, targets_b
            )

        loss_value = loss.item()
        scaler.scale(loss).backward()
        if max_grad_norm is not None:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        scaler.step(optimizer)
        scaler.update()
        if scheduler is not None:
            scheduler.step()

        preds = outputs.argmax(dim=1)
        running_loss += loss_value * labels.size(0)
        correct += preds.eq(targets_a).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / max(total, 1)
    epoch_acc = correct / max(total, 1)
    return {"loss": epoch_loss, "accuracy": epoch_acc}


def evaluate(
    model: KeywordNet,
    loader: DataLoader,
    device: torch.device,
    class_weights: Tensor,
) -> Dict[str, float]:
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for _, specs, labels in loader:
            specs = specs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            outputs = model(specs)
            loss = F.cross_entropy(
                outputs,
                labels,
                weight=class_weights,
                reduction="sum",
            )
            running_loss += loss.item()
            preds = outputs.argmax(dim=1)
            correct += preds.eq(labels).sum().item()
            total += labels.size(0)
    epoch_loss = running_loss / max(total, 1)
    epoch_acc = correct / max(total, 1)
    return {"loss": epoch_loss, "accuracy": epoch_acc}


def save_checkpoint(
    path: Path,
    epoch: int,
    model: KeywordNet,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler],
    scaler: torch.cuda.amp.GradScaler,
    idx_to_keyword: Sequence[str],
    metrics: Dict[str, float],
) -> None:
    checkpoint = {
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
        "scaler_state": scaler.state_dict(),
        "idx_to_keyword": list(idx_to_keyword),
        "metrics": metrics,
    }
    torch.save(checkpoint, path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Keyword Spotting Training Script")
    parser.add_argument("--train_csv", type=str, required=True, help="Path to train CSV")
    parser.add_argument("--val_csv", type=str, required=True, help="Path to val CSV")
    parser.add_argument("--output_dir", type=str, default="checkpoints")
    parser.add_argument("--sample_rate", type=int, default=16_000)
    parser.add_argument("--duration", type=float, default=1.5)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--learning_rate", type=float, default=3e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--label_smoothing", type=float, default=0.1)
    parser.add_argument("--mixup_alpha", type=float, default=0.2)
    parser.add_argument("--max_grad_norm", type=float, default=5.0)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    train_manifest = Path(args.train_csv).resolve()
    val_manifest = Path(args.val_csv).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(train_manifest)
    idx_to_keyword = sorted(train_df["label"].unique())

    sample_rate = args.sample_rate
    target_num_samples = int(sample_rate * args.duration)
    mel_kwargs = {
        "n_fft": 640,
        "hop_length": 160,
        "n_mels": 40,
        "win_length": 640,
        "f_min": 20.0,
        "f_max": sample_rate / 2.0,
        "center": True,
        "power": 2.0,
        "pad_mode": "reflect",
    }

    print("Computing CMVN statistics...")
    mean, std = compute_normalization_stats(
        train_manifest,
        sample_rate,
        target_num_samples,
        mel_kwargs,
    )

    
    torch.save(mean, output_dir / "cmvn_mean.pt")
    torch.save(std, output_dir / "cmvn_std.pt")

    spec_scaler = SpecScaler(mean, std)

    class_weights = compute_class_weights(train_manifest, idx_to_keyword)

    train_dataset = SpotterDataset(
        manifest_path=train_manifest,
        idx_to_keyword=idx_to_keyword,
        sample_rate=sample_rate,
        target_num_samples=target_num_samples,
        mel_kwargs=mel_kwargs,
        spec_scaler=spec_scaler,
        is_train=True,
    )
    val_dataset = SpotterDataset(
        manifest_path=val_manifest,
        idx_to_keyword=idx_to_keyword,
        sample_rate=sample_rate,
        target_num_samples=target_num_samples,
        mel_kwargs=mel_kwargs,
        spec_scaler=spec_scaler,
        is_train=False,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=collate_fn,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = KeywordNet(n_mels=mel_kwargs["n_mels"], n_classes=len(idx_to_keyword))
    model.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=args.learning_rate,
        epochs=args.epochs,
        steps_per_epoch=len(train_loader),
        pct_start=0.1,
        div_factor=10.0,
        final_div_factor=1e4,
    )
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    criterion = torch.nn.CrossEntropyLoss(
        weight=class_weights.to(device),
        label_smoothing=args.label_smoothing,
    )
    class_weights_device = class_weights.to(device)

    best_val_acc = 0.0
    start_time = time.time()

    for epoch in range(args.epochs):
        epoch_start = time.time()
        train_metrics = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            criterion=criterion,
            device=device,
            mixup_alpha=args.mixup_alpha,
            max_grad_norm=args.max_grad_norm,
        )
        val_metrics = evaluate(
            model=model,
            loader=val_loader,
            device=device,
            class_weights=class_weights_device,
        )

        epoch_time = time.time() - epoch_start
        print(
            f"Epoch {epoch + 1:03d}/{args.epochs:03d} | "
            f"train_loss: {train_metrics['loss']:.4f} | "
            f"train_acc: {train_metrics['accuracy']:.4f} | "
            f"val_loss: {val_metrics['loss']:.4f} | "
            f"val_acc: {val_metrics['accuracy']:.4f} | "
            f"time: {epoch_time:.1f}s"
        )

        last_checkpoint = output_dir / "last.pt"
        save_checkpoint(
            path=last_checkpoint,
            epoch=epoch + 1,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            idx_to_keyword=idx_to_keyword,
            metrics={"train": train_metrics, "val": val_metrics},
        )

        if val_metrics["accuracy"] > best_val_acc:
            best_val_acc = val_metrics["accuracy"]
            best_checkpoint = output_dir / "best.pt"
            save_checkpoint(
                path=best_checkpoint,
                epoch=epoch + 1,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                idx_to_keyword=idx_to_keyword,
                metrics={"train": train_metrics, "val": val_metrics},
            )
            print(f"  ↳ New best model saved (val_acc={best_val_acc:.4f})")

    total_time = time.time() - start_time
    print(f"Training finished in {total_time / 60.0:.1f} minutes.")


if __name__ == "__main__":
    main()