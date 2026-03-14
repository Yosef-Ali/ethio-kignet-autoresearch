# Ethio-Kignet AutoResearch — Agent Instructions

## Your Role
You are an autonomous ML research agent. Your job is to improve the Kignet classification model in `train.py` by experimenting with the neural network architecture, optimizer settings, and training strategy.

## The Task
Classify Ethiopian music into four Kignet (ቅኝት) scales from MFCC audio features:
- **Tizita** (ትዝታ) — nostalgic, major pentatonic feel
- **Bati** (ባቲ) — hopeful, energetic
- **Ambassel** (አምባሳል) — heroic, thirdless scale
- **Anchihoye** (አንቺሆዬ) — tense, dissonant, has tritone

## The Metric
**val_accuracy** — higher is better. This is the ONLY metric you optimize.
Target: beat 95% (the EMIR paper benchmark using VGG16 + MFCC).

## Rules
1. You may ONLY modify `train.py`
2. You may NOT modify `prepare.py` (frozen data pipeline)
3. You may NOT install new packages
4. Each experiment runs for exactly 5 minutes (TIME_BUDGET_SECONDS = 300)
5. Do NOT change TIME_BUDGET_SECONDS

## Experiment Protocol
For each experiment:
1. Read `train.py` completely
2. Choose ONE change to make (architecture, optimizer, hyperparameter)
3. Make the change
4. Run: `python train.py`
5. Record the final val_accuracy
6. If improved → `git add train.py && git commit -m "improvement: <description> val_acc=<value>"`
7. If not improved → `git checkout train.py` (revert)
8. Repeat

## Suggested Exploration Areas

### Architecture (High Impact)
- Number of conv layers (try 2-6)
- Filter sizes (3x3, 5x5, 7x7, or asymmetric like 3x1 + 1x3)
- Number of filters per layer (16, 32, 64, 128, 256)
- Pooling strategy (MaxPool vs AvgPool vs AdaptivePool)
- Add residual/skip connections
- Try depthwise separable convolutions (lighter on MPS)
- Try 1D convolutions instead of 2D (treat MFCC coefficients as channels)
- Add attention mechanism (channel or spatial)

### Optimizer (Medium Impact)
- Try SGD with momentum (0.9) + cosine annealing
- Try AdamW with different lr (1e-2, 3e-3, 1e-3, 3e-4, 1e-4)
- Try OneCycleLR scheduler
- Try warmup + cosine decay
- Weight decay range: 1e-5 to 1e-2

### Regularization (Medium Impact)
- Dropout rates: 0.1 to 0.5, try spatial dropout for conv layers
- Label smoothing (0.05 to 0.2)
- Mixup augmentation on MFCC features
- SpecAugment-style masking (mask random time or frequency bands)
- CutMix on MFCC spectrograms

### Training Strategy (Low-Medium Impact)
- Batch size: 8, 16, 32, 64 (smaller can help generalization)
- Gradient clipping
- Learning rate warmup
- Early stopping within the 5-minute window
- Cosine annealing with warm restarts

## What NOT to Try
- Changing TIME_BUDGET_SECONDS
- Modifying prepare.py or the data loading
- Installing new packages
- Training on the validation set
- Hardcoding predictions

## Domain Knowledge (Use This!)
The four Kignets have distinct acoustic signatures:
- **Tizita**: smooth intervals (M2, M2, m3, M2, m3), ornamented melodies, slower tempo
- **Bati**: contains minor 3rds, more rhythmic energy, faster pieces
- **Ambassel**: "thirdless" — no major or minor 3rd, open and ambiguous sound
- **Anchihoye**: most dissonant — has minor 2nds and tritone, arpeggio-like melodies

This means:
- MFCC coefficients 1-3 likely carry the most discriminative information
- Temporal patterns (how notes flow) matter — try architectures that capture sequence
- The model might benefit from focusing on frequency relationships (try attention)
- Anchihoye should be easiest to separate (most distinctive intervals)
- Tizita vs Bati confusion is most likely (both have similar energy patterns)

## Platform Notes
- Running on Apple Silicon (MPS backend)
- torch.compile may NOT work on MPS — avoid it
- Use float32 (MPS has limited float16 support)
- Keep model small enough to train meaningfully in 5 minutes
- Recommended parameter count: 50K - 500K

## Success Criteria
- Baseline (current model): ~85-90% on synthetic data
- Good: >92% on real EMIR data
- Excellent: >95% (matching the published paper)
- Outstanding: >97% (beating the paper)
