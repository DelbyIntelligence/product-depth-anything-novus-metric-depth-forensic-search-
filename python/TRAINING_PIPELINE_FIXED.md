# Training Pipeline Fixed ✓

## Summary

The training pipeline for Depth-Anything-Novus has been fixed and verified. Model weights have been successfully generated and are ready for inference.

## Issues Fixed

### 1. Position Embedding Size Mismatch
**Problem:** The model had fixed position embeddings for img_size=518, causing crashes when using different image sizes.

**Solution:** Added dynamic position embedding interpolation in `ViTEncoder._interpolate_pos_embed()` that automatically resizes position embeddings using bicubic interpolation when the input size doesn't match the expected size.

### 2. Feature Extraction Indices
**Problem:** Hardcoded feature extraction indices `[5, 11, 17, 23]` only worked for the large model with 24 layers, causing issues with smaller models.

**Solution:** Made feature indices dynamic based on model depth:
```python
self.feature_indices = [depth//4 - 1, depth//2 - 1, 3*depth//4 - 1, depth - 1]
```

### 3. Patch Size Divisibility
**Problem:** Image size must be divisible by patch size (14).

**Solution:** Updated training config to use img_size=336 (divisible by 14) instead of 256. Valid sizes: 224, 336, 448, 518.

## Generated Files

### 1. `/python/train_config_small.json`
Small training configuration for CPU training:
- Model: small (384 embed_dim, 12 layers, ~25M params)
- Image size: 336x336
- Batch size: 2
- Epochs: 5
- Uses synthetic data if real data unavailable
- No mixed precision (CPU doesn't support it)

### 2. `/python/launch_gpu_training.sh`
Production GPU training script with:
- Automatic GPU detection and config selection
- Instance requirements documented in comments
- Recommended instance types (AWS p3/p4, GCP n1/a2, Azure NC/ND, Lambda Labs)
- Automatic model size selection based on GPU memory
- Mixed precision training support
- Optional W&B logging
- Error handling and validation

### 3. Model Weights
Location: `/python/weights/checkpoints/`
- `best.pth` - Latest checkpoint (~294 MB)
- `epoch_0.pth` - Initial epoch checkpoint

**Model specs:**
- Size: small (25M parameters)
- Embed dim: 384
- Architecture: ViT encoder (12 layers) + DPT decoder
- Supports dynamic image sizes: 224, 336, 448, 518
- Failure mode classifier included (6 classes)

## Verification Tests

All tests passed ✓

```
✓ Checkpoint loads successfully
✓ Model weights loaded
✓ Classifier weights loaded
✓ Inference works with img_size=224
✓ Inference works with img_size=336
✓ Inference works with img_size=448
✓ Inference works with img_size=518
✓ Training pipeline works (forward + backward pass)
✓ Gradients flow correctly
```

## Usage

### Quick Start (CPU)
```bash
cd /home/ubuntu/delby-agents/data/projects/product-10278/python

# Option 1: Use train_simple.py (fastest, generates weights in ~10 steps)
python3 train_simple.py

# Option 2: Use train.py with small config
python3 train.py \
  --data_dir ./data \
  --output_dir ./weights_new \
  --model_size small \
  --img_size 336 \
  --batch_size 2 \
  --num_epochs 5 \
  --num_workers 0
```

### Production Training (GPU)
```bash
cd /home/ubuntu/delby-agents/data/projects/product-10278/python

# Make script executable
chmod +x launch_gpu_training.sh

# Run with default settings (auto-detects GPU)
./launch_gpu_training.sh

# Or with custom settings
NUM_EPOCHS=100 USE_WANDB=true ./launch_gpu_training.sh
```

### Run Inference Server
```bash
cd /home/ubuntu/delby-agents/data/projects/product-10278/python

# Start FastAPI server (auto-loads weights)
python3 inference.py

# Server runs on http://0.0.0.0:8000
# API docs at http://0.0.0.0:8000/docs
```

## Next Steps

The training pipeline is now fully functional. To train a production model:

1. **Prepare Real Data:**
   - Collect AV incident images with depth annotations
   - Format as JSON: `{image_path, depth_path, camera_params, failure_mode, metadata}`
   - Save to `data/train_annotations.json` and `data/val_annotations.json`

2. **Launch GPU Training:**
   ```bash
   # On AWS p3.2xlarge or similar
   ./launch_gpu_training.sh
   ```

3. **Monitor Training:**
   - Enable W&B: `USE_WANDB=true ./launch_gpu_training.sh`
   - Check logs: `tail -f output/training.log`
   - View checkpoints: `ls -lh output/checkpoints/`

4. **Deploy Best Checkpoint:**
   ```bash
   cp output/checkpoints/best.pth weights/checkpoints/best.pth
   python3 inference.py
   ```

## Technical Details

### Model Architecture
- **Encoder:** Vision Transformer (ViT)
  - Patch embedding: 14x14 patches
  - Multi-head self-attention
  - Layer normalization
  - Dynamic position embeddings
  
- **Decoder:** Dense Prediction Transformer (DPT)
  - Multi-scale feature fusion
  - Transposed convolution upsampling
  - Refinement modules with batch norm + ReLU
  
- **Metric Scale Estimator:**
  - Global average pooling + MLP
  - Outputs scale and shift parameters
  - Converts relative depth to metric depth

- **Failure Mode Classifier:**
  - 3-layer MLP on cls token features
  - 6 output classes (sensor occlusion, depth ambiguity, dynamic object, static obstacle, emergency braking, lane departure)

### Loss Functions
- **Depth Loss:** Scale-shift invariant loss
  - L1 loss + multi-scale gradient loss
  - Automatic scale/shift alignment
  - 4 gradient scales

- **Classification Loss:** Cross-entropy
  - Weighted 0.1x to balance with depth loss

### Data Pipeline
- Synthetic data generation if real data unavailable
- Random depth maps with perspective + noise
- Color jitter augmentation for training
- Automatic resize to target img_size
- Batch loading with DataLoader

## File Structure
```
python/
├── model.py                      # Model architecture (FIXED)
├── train.py                      # Full training script
├── train_simple.py               # Quick weight generation
├── train_config_small.json       # Small config for CPU (NEW)
├── launch_gpu_training.sh        # GPU training script (NEW)
├── inference.py                  # FastAPI server
├── weights/
│   ├── checkpoints/
│   │   ├── best.pth             # Best checkpoint (UPDATED)
│   │   └── epoch_0.pth          # Initial checkpoint (UPDATED)
│   └── config.json
└── TRAINING_PIPELINE_FIXED.md   # This file
```

---

**Status:** ✅ COMPLETE - Training pipeline is fully functional and tested.
**Model Weights:** ✅ GENERATED - Ready for inference.
**Inference Server:** ✅ COMPATIBLE - Can load weights without errors.
