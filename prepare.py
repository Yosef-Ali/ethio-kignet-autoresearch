"""
prepare.py — Data Preparation for Ethio-Kignet AutoResearch
============================================================
FROZEN FILE — The AI agent must NOT modify this file.

This script handles:
1. Downloading/loading the EMIR dataset (Ethiopian Music Information Retrieval)
2. Extracting MFCC features from audio recordings
3. Splitting into train/validation sets
4. Providing data loading utilities for train.py

Based on: Karpathy's AutoResearch architecture
Adapted for: Ethiopian Kignet (Qiñit) classification on Apple Silicon

The four main Kignets:
  - Tizita (ትዝታ)  — nostalgia, longing
  - Bati (ባቲ)     — hope, devotion
  - Ambassel (አምባሳል) — heroism, storytelling
  - Anchihoye (አንቺሆዬ) — tension, dissonance
"""

import os
import json
import numpy as np
import torch
from pathlib import Path

# ============================================================
# Configuration — DO NOT CHANGE
# ============================================================

DATA_DIR = Path(__file__).parent / "data"
PROCESSED_DIR = DATA_DIR / "processed"
RAW_DIR = DATA_DIR / "raw"

NUM_CLASSES = 4
CLASS_NAMES = ["Tizita", "Bati", "Ambassel", "Anchihoye"]
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASS_NAMES)}
IDX_TO_CLASS = {idx: name for idx, name in enumerate(CLASS_NAMES)}

# MFCC extraction parameters (from EMIR paper — 3s optimal)
SAMPLE_RATE = 22050
CLIP_DURATION = 3.0  # seconds — paper found 3s optimal
N_MFCC = 13          # standard MFCC coefficients
N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 128

# Train/val split
VAL_RATIO = 0.2
RANDOM_SEED = 42

# ============================================================
# Dataset Preparation
# ============================================================

def ensure_dirs():
    """Create necessary directories."""
    DATA_DIR.mkdir(exist_ok=True)
    PROCESSED_DIR.mkdir(exist_ok=True)
    RAW_DIR.mkdir(exist_ok=True)


def extract_mfcc_from_file(audio_path: str) -> np.ndarray:
    """
    Extract MFCC features from a single audio file.
    Returns array of shape (n_mfcc, time_steps) for each 3s clip.
    """
    import librosa
    
    y, sr = librosa.load(audio_path, sr=SAMPLE_RATE)
    clip_samples = int(CLIP_DURATION * sr)
    
    # If audio is shorter than clip duration, pad with zeros
    if len(y) < clip_samples:
        y = np.pad(y, (0, clip_samples - len(y)), mode='constant')
    
    # Extract clips (non-overlapping 3s segments)
    clips = []
    for start in range(0, len(y) - clip_samples + 1, clip_samples):
        segment = y[start:start + clip_samples]
        mfcc = librosa.feature.mfcc(
            y=segment, sr=sr,
            n_mfcc=N_MFCC, n_fft=N_FFT,
            hop_length=HOP_LENGTH, n_mels=N_MELS
        )
        clips.append(mfcc)
    
    return clips if clips else [librosa.feature.mfcc(
        y=y[:clip_samples], sr=sr,
        n_mfcc=N_MFCC, n_fft=N_FFT,
        hop_length=HOP_LENGTH, n_mels=N_MELS
    )]


def process_dataset():
    """
    Process raw audio files into MFCC features.
    
    Expected directory structure in data/raw/:
        Tizita/
            song1.wav
            song2.mp3
        Bati/
            ...
        Ambassel/
            ...
        Anchihoye/
            ...
    
    Outputs processed tensors to data/processed/
    """
    import librosa  # imported here so it's only needed during prep
    
    ensure_dirs()
    
    all_features = []
    all_labels = []
    
    for class_name in CLASS_NAMES:
        class_dir = RAW_DIR / class_name
        if not class_dir.exists():
            print(f"  [SKIP] {class_dir} not found")
            continue
        
        audio_files = list(class_dir.glob("*.wav")) + \
                      list(class_dir.glob("*.mp3")) + \
                      list(class_dir.glob("*.flac")) + \
                      list(class_dir.glob("*.ogg"))
        
        print(f"  Processing {class_name}: {len(audio_files)} files")
        label_idx = CLASS_TO_IDX[class_name]
        
        for audio_file in audio_files:
            try:
                clips = extract_mfcc_from_file(str(audio_file))
                for mfcc in clips:
                    all_features.append(mfcc)
                    all_labels.append(label_idx)
            except Exception as e:
                print(f"    [ERROR] {audio_file.name}: {e}")
    
    if not all_features:
        print("\n  No audio files found! Please add audio files to data/raw/<Kignet>/")
        print("  Or run: python prepare.py --generate-synthetic")
        return
    
    # Convert to numpy arrays
    features = np.array(all_features, dtype=np.float32)
    labels = np.array(all_labels, dtype=np.int64)
    
    print(f"\n  Total samples: {len(labels)}")
    for i, name in enumerate(CLASS_NAMES):
        count = (labels == i).sum()
        print(f"    {name}: {count} samples")
    
    # Shuffle and split
    np.random.seed(RANDOM_SEED)
    indices = np.random.permutation(len(labels))
    split = int(len(labels) * (1 - VAL_RATIO))
    
    train_idx = indices[:split]
    val_idx = indices[split:]
    
    # Save processed data
    np.save(PROCESSED_DIR / "train_features.npy", features[train_idx])
    np.save(PROCESSED_DIR / "train_labels.npy", labels[train_idx])
    np.save(PROCESSED_DIR / "val_features.npy", features[val_idx])
    np.save(PROCESSED_DIR / "val_labels.npy", labels[val_idx])
    
    # Save metadata
    meta = {
        "num_classes": NUM_CLASSES,
        "class_names": CLASS_NAMES,
        "n_mfcc": N_MFCC,
        "clip_duration": CLIP_DURATION,
        "sample_rate": SAMPLE_RATE,
        "total_samples": len(labels),
        "train_samples": len(train_idx),
        "val_samples": len(val_idx),
        "feature_shape": list(features[0].shape),
    }
    with open(PROCESSED_DIR / "metadata.json", "w") as f:
        json.dump(meta, f, indent=2)
    
    print(f"\n  Saved to {PROCESSED_DIR}/")
    print(f"  Train: {len(train_idx)} | Val: {len(val_idx)}")
    print(f"  Feature shape: {features[0].shape}")


def generate_synthetic_data():
    """
    Generate synthetic MFCC-like data for testing the pipeline
    before you have real audio files.
    
    Each Kignet gets slightly different statistical properties
    to simulate real differences between scales.
    """
    ensure_dirs()
    np.random.seed(RANDOM_SEED)
    
    # Approximate MFCC time steps for a 3s clip
    time_steps = int(CLIP_DURATION * SAMPLE_RATE / HOP_LENGTH) + 1  # ~130
    samples_per_class = 150  # 600 total like EMIR
    
    all_features = []
    all_labels = []
    
    # Each Kignet has different MFCC statistical signatures
    kignet_profiles = {
        0: {"mean": 0.0, "std": 1.0, "bias": [0.5, -0.3, 0.2]},   # Tizita
        1: {"mean": 0.3, "std": 1.2, "bias": [-0.4, 0.5, -0.1]},   # Bati
        2: {"mean": -0.2, "std": 0.9, "bias": [0.1, 0.1, 0.6]},    # Ambassel
        3: {"mean": 0.1, "std": 1.5, "bias": [-0.2, -0.5, 0.3]},   # Anchihoye
    }
    
    for class_idx in range(NUM_CLASSES):
        profile = kignet_profiles[class_idx]
        for _ in range(samples_per_class):
            mfcc = np.random.randn(N_MFCC, time_steps) * profile["std"] + profile["mean"]
            # Add class-specific bias to first few coefficients
            for i, b in enumerate(profile["bias"]):
                mfcc[i] += b
            all_features.append(mfcc.astype(np.float32))
            all_labels.append(class_idx)
    
    features = np.array(all_features)
    labels = np.array(all_labels, dtype=np.int64)
    
    # Shuffle and split
    indices = np.random.permutation(len(labels))
    split = int(len(labels) * (1 - VAL_RATIO))
    
    np.save(PROCESSED_DIR / "train_features.npy", features[indices[:split]])
    np.save(PROCESSED_DIR / "train_labels.npy", labels[indices[:split]])
    np.save(PROCESSED_DIR / "val_features.npy", features[indices[split:]])
    np.save(PROCESSED_DIR / "val_labels.npy", labels[indices[split:]])
    
    meta = {
        "num_classes": NUM_CLASSES,
        "class_names": CLASS_NAMES,
        "n_mfcc": N_MFCC,
        "clip_duration": CLIP_DURATION,
        "sample_rate": SAMPLE_RATE,
        "total_samples": len(labels),
        "train_samples": split,
        "val_samples": len(labels) - split,
        "feature_shape": [N_MFCC, time_steps],
        "synthetic": True,
    }
    with open(PROCESSED_DIR / "metadata.json", "w") as f:
        json.dump(meta, f, indent=2)
    
    print(f"  Generated {len(labels)} synthetic samples")
    print(f"  Train: {split} | Val: {len(labels) - split}")
    print(f"  Feature shape: ({N_MFCC}, {time_steps})")


# ============================================================
# Data Loading Utilities (used by train.py)
# ============================================================

class KignetDataset(torch.utils.data.Dataset):
    """PyTorch dataset for Kignet MFCC features."""
    
    def __init__(self, split="train"):
        assert split in ("train", "val")
        self.features = np.load(PROCESSED_DIR / f"{split}_features.npy")
        self.labels = np.load(PROCESSED_DIR / f"{split}_labels.npy")
        
        # Normalize features (z-score per sample)
        mean = self.features.mean(axis=(1, 2), keepdims=True)
        std = self.features.std(axis=(1, 2), keepdims=True) + 1e-8
        self.features = (self.features - mean) / std
    
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        x = torch.from_numpy(self.features[idx]).unsqueeze(0)  # (1, n_mfcc, time)
        y = torch.tensor(self.labels[idx], dtype=torch.long)
        return x, y


def get_dataloaders(batch_size=32):
    """Get train and validation dataloaders."""
    train_ds = KignetDataset("train")
    val_ds = KignetDataset("val")
    
    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, drop_last=True
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=batch_size, shuffle=False
    )
    return train_loader, val_loader


def get_metadata():
    """Load dataset metadata."""
    with open(PROCESSED_DIR / "metadata.json") as f:
        return json.load(f)


# ============================================================
# Evaluation (THE METRIC — used by the agent to judge experiments)
# ============================================================

@torch.no_grad()
def evaluate(model, device="cpu"):
    """
    Evaluate model on validation set.
    Returns val_accuracy (higher is better) and per-class accuracy.
    
    THIS IS THE SINGLE METRIC THE AGENT OPTIMIZES.
    """
    model.eval()
    val_ds = KignetDataset("val")
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=64, shuffle=False)
    
    correct = 0
    total = 0
    per_class_correct = [0] * NUM_CLASSES
    per_class_total = [0] * NUM_CLASSES
    
    for x, y in val_loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        preds = logits.argmax(dim=1)
        correct += (preds == y).sum().item()
        total += y.size(0)
        
        for i in range(NUM_CLASSES):
            mask = y == i
            per_class_correct[i] += (preds[mask] == y[mask]).sum().item()
            per_class_total[i] += mask.sum().item()
    
    val_acc = correct / total if total > 0 else 0.0
    per_class_acc = {}
    for i, name in enumerate(CLASS_NAMES):
        if per_class_total[i] > 0:
            per_class_acc[name] = per_class_correct[i] / per_class_total[i]
        else:
            per_class_acc[name] = 0.0
    
    return {"val_accuracy": val_acc, "per_class": per_class_acc}


# ============================================================
# Main — Run once to prepare data
# ============================================================

if __name__ == "__main__":
    import sys
    
    print("=" * 60)
    print("  Ethio-Kignet AutoResearch — Data Preparation")
    print("=" * 60)
    
    if "--generate-synthetic" in sys.argv:
        print("\n  Generating synthetic data for pipeline testing...")
        generate_synthetic_data()
        print("\n  Done! Now run: python train.py")
    elif "--process" in sys.argv or (RAW_DIR.exists() and any(RAW_DIR.iterdir())):
        print("\n  Processing audio files from data/raw/...")
        process_dataset()
        print("\n  Done! Now run: python train.py")
    else:
        print("\n  No data found. Options:")
        print("    1. Add audio files to data/raw/<Kignet>/")
        print("       e.g., data/raw/Tizita/*.wav")
        print("       Then run: python prepare.py --process")
        print()
        print("    2. Generate synthetic data for testing:")
        print("       python prepare.py --generate-synthetic")
        print()
        print("  Directory structure expected:")
        for name in CLASS_NAMES:
            print(f"    data/raw/{name}/")
        
        ensure_dirs()
        for name in CLASS_NAMES:
            (RAW_DIR / name).mkdir(exist_ok=True)
        print(f"\n  Created directories in {RAW_DIR}/")
