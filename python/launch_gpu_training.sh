#!/bin/bash
#
# GPU Training Launch Script for Depth-Anything-Novus
#
# REQUIREMENTS:
# - GPU: NVIDIA A100 (40GB) or V100 (32GB) recommended
# - Minimum: RTX 3090 (24GB) or RTX 4090 (24GB)
# - CUDA: 11.8 or higher
# - RAM: 64GB+ system memory
# - Storage: 100GB+ for datasets and checkpoints
#
# RECOMMENDED INSTANCE TYPES:
# - AWS: p3.2xlarge (V100 16GB) or p4d.24xlarge (A100 40GB x8)
# - GCP: n1-standard-8 with 1x V100 or a2-highgpu-1g (A100)
# - Azure: NC6s_v3 (V100) or ND96asr_v4 (A100)
# - Lambda Labs: 1x A100 (cheapest) or 8x A100 (multi-GPU)
#
# SETUP:
# 1. Clone repo and install dependencies
# 2. Download training data to ./data/ or use synthetic data
# 3. Configure training parameters below
# 4. Run: bash launch_gpu_training.sh
#

set -e  # Exit on error

echo "=== Depth-Anything-Novus GPU Training ==="
echo ""

# Check CUDA availability
if ! python3 -c "import torch; assert torch.cuda.is_available(), 'CUDA not available'" 2>/dev/null; then
    echo "ERROR: CUDA not available. This script requires GPU."
    echo "Please run on a GPU instance or use train_config_small.json for CPU training."
    exit 1
fi

# Print GPU info
echo "GPU Information:"
python3 -c "
import torch
print(f'  Device: {torch.cuda.get_device_name(0)}')
print(f'  Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB')
print(f'  CUDA Version: {torch.version.cuda}')
print(f'  PyTorch Version: {torch.__version__}')
print(f'  GPUs Available: {torch.cuda.device_count()}')
"
echo ""

# Training configurations (choose one)
CONFIG_SMALL="small"    # 384 embed_dim, 12 layers, ~150M params, ~8GB VRAM
CONFIG_BASE="base"      # 768 embed_dim, 12 layers, ~300M params, ~16GB VRAM
CONFIG_LARGE="large"    # 1024 embed_dim, 24 layers, ~500M params, ~24GB VRAM

# Select config based on GPU memory
GPU_MEMORY=$(python3 -c "import torch; print(torch.cuda.get_device_properties(0).total_memory / 1e9)")
if (( $(echo "$GPU_MEMORY < 12" | bc -l) )); then
    MODEL_SIZE=$CONFIG_SMALL
    BATCH_SIZE=4
elif (( $(echo "$GPU_MEMORY < 20" | bc -l) )); then
    MODEL_SIZE=$CONFIG_BASE
    BATCH_SIZE=8
else
    MODEL_SIZE=$CONFIG_LARGE
    BATCH_SIZE=16
fi

echo "Selected Configuration:"
echo "  Model Size: $MODEL_SIZE"
echo "  Batch Size: $BATCH_SIZE"
echo ""

# Training parameters
DATA_DIR="${DATA_DIR:-./data}"
OUTPUT_DIR="${OUTPUT_DIR:-./output}"
NUM_EPOCHS="${NUM_EPOCHS:-50}"
LEARNING_RATE="${LR:-0.0001}"
NUM_GPUS=$(python3 -c "import torch; print(torch.cuda.device_count())")
IMG_SIZE="${IMG_SIZE:-518}"
NUM_WORKERS="${NUM_WORKERS:-8}"

echo "Training Parameters:"
echo "  Data Directory: $DATA_DIR"
echo "  Output Directory: $OUTPUT_DIR"
echo "  Epochs: $NUM_EPOCHS"
echo "  Learning Rate: $LEARNING_RATE"
echo "  Image Size: $IMG_SIZE"
echo "  Num GPUs: $NUM_GPUS"
echo "  Num Workers: $NUM_WORKERS"
echo ""

# Create output directory
mkdir -p $OUTPUT_DIR

# Optional: Enable Weights & Biases logging
USE_WANDB="${USE_WANDB:-false}"
WANDB_FLAG=""
if [ "$USE_WANDB" = "true" ]; then
    WANDB_FLAG="--use_wandb"
    echo "Weights & Biases logging: ENABLED"
    # Uncomment to login (run once)
    # wandb login
else
    echo "Weights & Biases logging: DISABLED"
fi
echo ""

# Optional: Mixed precision training (recommended for A100/V100)
USE_AMP="${USE_AMP:-true}"
AMP_FLAG=""
if [ "$USE_AMP" = "true" ]; then
    AMP_FLAG="--use_amp"
    echo "Mixed Precision Training: ENABLED"
else
    echo "Mixed Precision Training: DISABLED"
fi
echo ""

# Launch training
echo "Starting training..."
echo "Command: python3 train.py \\"
echo "  --data_dir $DATA_DIR \\"
echo "  --output_dir $OUTPUT_DIR \\"
echo "  --model_size $MODEL_SIZE \\"
echo "  --img_size $IMG_SIZE \\"
echo "  --batch_size $BATCH_SIZE \\"
echo "  --num_epochs $NUM_EPOCHS \\"
echo "  --lr $LEARNING_RATE \\"
echo "  --num_workers $NUM_WORKERS \\"
echo "  --num_gpus $NUM_GPUS \\"
echo "  $AMP_FLAG $WANDB_FLAG"
echo ""
echo "Press Ctrl+C to stop training"
echo "Checkpoints will be saved to: $OUTPUT_DIR/checkpoints/"
echo "================================================================"
echo ""

# Run training with error handling
python3 train.py \
    --data_dir "$DATA_DIR" \
    --output_dir "$OUTPUT_DIR" \
    --model_size "$MODEL_SIZE" \
    --img_size "$IMG_SIZE" \
    --batch_size "$BATCH_SIZE" \
    --num_epochs "$NUM_EPOCHS" \
    --lr "$LEARNING_RATE" \
    --num_workers "$NUM_WORKERS" \
    --num_gpus "$NUM_GPUS" \
    $AMP_FLAG \
    $WANDB_FLAG \
    || {
        echo ""
        echo "ERROR: Training failed!"
        echo "Check the error message above for details."
        exit 1
    }

echo ""
echo "=== Training Complete ==="
echo "Checkpoints saved to: $OUTPUT_DIR/checkpoints/"
echo "Best model: $OUTPUT_DIR/checkpoints/best.pth"
echo ""
echo "To run inference:"
echo "  python3 inference.py"
echo ""
echo "To resume training:"
echo "  # Add --resume flag to train.py (not implemented yet)"
echo ""
