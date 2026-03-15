"""
train.py — Kignet Classification Model & Training Loop
========================================================
EDITABLE FILE — The AI agent can modify ANYTHING in this file.

This file contains:
- The CNN model architecture for Kignet classification
- The optimizer configuration
- The training loop
- The evaluation call

The agent should experiment with:
- Model architecture (layers, filters, pooling, dropout)
- Optimizer settings (lr, weight_decay, scheduler)
- Batch size and training strategy
- Data augmentation
- Regularization techniques

Metric to optimize: val_accuracy (higher is better)
Time budget: 5 minutes per experiment
"""

import time
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path

# Import frozen utilities from prepare.py
from prepare import (
    get_dataloaders, evaluate, get_metadata,
    NUM_CLASSES, CLASS_NAMES, N_MFCC
)

# ============================================================
# Device Setup (MPS for Apple Silicon, CUDA for NVIDIA, else CPU)
# ============================================================

def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# ============================================================
# Model Architecture — AGENT: Modify freely!
# ============================================================

class KignetClassifier(nn.Module):
    """
    CNN classifier for Ethiopian Kignet (Qiñit) detection from MFCC features.
    
    Input shape: (batch, 1, n_mfcc, time_steps) — like a 1-channel image
    Output: (batch, 4) — logits for [Tizita, Bati, Ambassel, Anchihoye]
    
    AGENT: You can change anything here — number of layers, filter sizes,
    pooling strategy, activation functions, dropout rates, etc.
    """
    
    def __init__(self):
        super().__init__()
        
        # Conv Block 1
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(2)
        
        # Conv Block 2
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(2)
        
        # Conv Block 3
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.pool3 = nn.MaxPool2d(2)

        # Conv Block 4
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(256)
        self.pool4 = nn.AdaptiveAvgPool2d((1, 1))

        # Classifier head
        self.dropout = nn.Dropout(0.0)
        self.fc = nn.Linear(256, NUM_CLASSES)
    
    def forward(self, x):
        # x shape: (batch, 1, n_mfcc, time_steps)
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        x = self.pool3(F.relu(self.bn3(self.conv3(x))))
        x = self.pool4(F.relu(self.bn4(self.conv4(x))))
        x = x.flatten(1)
        x = self.dropout(x)
        x = self.fc(x)
        return x


# ============================================================
# Training Configuration — AGENT: Modify freely!
# ============================================================

BATCH_SIZE = 32
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
TIME_BUDGET_SECONDS = 5 * 60  # 5 minutes — FIXED, do not change

# ============================================================
# Training Loop
# ============================================================

def train():
    device = get_device()
    print(f"\n  Device: {device}")
    
    # Load data
    meta = get_metadata()
    print(f"  Dataset: {meta['train_samples']} train, {meta['val_samples']} val")
    print(f"  Feature shape: {meta['feature_shape']}")
    print(f"  Classes: {CLASS_NAMES}")
    
    train_loader, val_loader = get_dataloaders(batch_size=BATCH_SIZE)
    
    # Create model
    model = KignetClassifier().to(device)
    num_params = sum(p.numel() for p in model.parameters())
    print(f"  Model parameters: {num_params:,}")
    
    # Optimizer — AGENT: try different optimizers, schedulers, etc.
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=20, T_mult=1, eta_min=1e-5
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    
    # Training loop with fixed time budget
    start_time = time.time()
    epoch = 0
    best_val_acc = 0.0
    
    print(f"\n  Training for {TIME_BUDGET_SECONDS}s...")
    print("  " + "-" * 50)
    
    while True:
        elapsed = time.time() - start_time
        if elapsed >= TIME_BUDGET_SECONDS:
            break
        
        epoch += 1
        model.train()
        epoch_loss = 0.0
        epoch_correct = 0
        epoch_total = 0
        
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step(epoch - 1 + epoch_total / len(train_loader.dataset))

            epoch_loss += loss.item() * y.size(0)
            epoch_correct += (logits.argmax(1) == y).sum().item()
            epoch_total += y.size(0)
            
            # Check time budget after each batch
            if time.time() - start_time >= TIME_BUDGET_SECONDS:
                break
        
        # Evaluate at end of each epoch
        train_acc = epoch_correct / epoch_total if epoch_total > 0 else 0
        avg_loss = epoch_loss / epoch_total if epoch_total > 0 else 0
        
        results = evaluate(model, device)
        val_acc = results["val_accuracy"]
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            # Save best model
            torch.save(model.state_dict(), Path(__file__).parent / "best_model.pt")
        
        elapsed = time.time() - start_time
        remaining = max(0, TIME_BUDGET_SECONDS - elapsed)
        
        print(f"  Epoch {epoch:3d} | "
              f"Loss: {avg_loss:.4f} | "
              f"Train: {train_acc:.4f} | "
              f"Val: {val_acc:.4f} | "
              f"Best: {best_val_acc:.4f} | "
              f"Time left: {remaining:.0f}s")

    # ============================================================
    # Final Results — THE AGENT READS THIS
    # ============================================================
    
    total_time = time.time() - start_time
    
    # Load best model and do final evaluation
    best_state = torch.load(
        Path(__file__).parent / "best_model.pt",
        map_location=device, weights_only=True
    )
    model.load_state_dict(best_state)
    final_results = evaluate(model, device)
    
    print("\n" + "=" * 60)
    print("  FINAL RESULTS")
    print("=" * 60)
    print(f"  val_accuracy: {final_results['val_accuracy']:.6f}")
    print(f"  Epochs completed: {epoch}")
    print(f"  Training time: {total_time:.1f}s")
    print(f"  Model parameters: {num_params:,}")
    print(f"  Per-class accuracy:")
    for name, acc in final_results['per_class'].items():
        bar = "█" * int(acc * 20) + "░" * (20 - int(acc * 20))
        print(f"    {name:12s} {bar} {acc:.4f}")
    
    # Save results as JSON for the agent to parse
    result_file = Path(__file__).parent / "last_result.json"
    result_data = {
        "val_accuracy": final_results["val_accuracy"],
        "per_class": final_results["per_class"],
        "epochs": epoch,
        "training_time_seconds": total_time,
        "model_params": num_params,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
    }
    with open(result_file, "w") as f:
        json.dump(result_data, f, indent=2)
    
    print(f"\n  Results saved to: {result_file}")
    print(f"  val_accuracy = {final_results['val_accuracy']:.6f}")


if __name__ == "__main__":
    print("=" * 60)
    print("  Ethio-Kignet AutoResearch — Training")
    print("=" * 60)
    train()
