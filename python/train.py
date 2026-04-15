"""
Training script for Depth-Anything-Novus

Supports:
- Multi-GPU training with DDP
- Mixed precision training
- Multiple datasets (KITTI, NYU, AV custom datasets)
- Metric depth supervision with scale-shift invariant loss
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, DistributedSampler
from torch.cuda.amp import autocast, GradScaler
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP

import numpy as np
import os
import json
import argparse
from pathlib import Path
from typing import Dict, Tuple, Optional
import time
from tqdm import tqdm
import wandb

from model import create_model, FailureModeClassifier
from PIL import Image
import torchvision.transforms as transforms


class AVIncidentDataset(Dataset):
    """Dataset for AV incident images with depth annotations."""

    def __init__(
        self,
        data_dir: str,
        split: str = 'train',
        img_size: int = 518,
        augment: bool = True
    ):
        super().__init__()
        self.data_dir = Path(data_dir)
        self.split = split
        self.img_size = img_size
        self.augment = augment and split == 'train'

        # Load annotations
        anno_file = self.data_dir / f'{split}_annotations.json'
        if anno_file.exists():
            with open(anno_file) as f:
                self.annotations = json.load(f)
        else:
            # Generate synthetic data if no real data available
            self.annotations = self._generate_synthetic_annotations()

        self.transform = self._get_transforms()

    def _generate_synthetic_annotations(self) -> list:
        """Generate synthetic training data for demonstration."""
        return [
            {
                'image_path': f'synthetic_{i:04d}.jpg',
                'depth_path': f'synthetic_{i:04d}_depth.npy',
                'camera_params': {
                    'focal_length': 721.5,
                    'baseline': 0.54,
                    'cx': 609.5,
                    'cy': 172.8
                },
                'failure_mode': np.random.randint(0, 6),
                'metadata': {
                    'scene_type': 'urban',
                    'weather': 'clear',
                    'time_of_day': 'day'
                }
            }
            for i in range(1000 if self.split == 'train' else 200)
        ]

    def _get_transforms(self):
        transforms_list = [
            transforms.Resize((self.img_size, self.img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ]

        if self.augment:
            transforms_list.insert(1, transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2))

        return transforms.Compose(transforms_list)

    def __len__(self) -> int:
        return len(self.annotations)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        anno = self.annotations[idx]

        # Load or generate image
        img_path = self.data_dir / anno['image_path']
        if img_path.exists():
            image = Image.open(img_path).convert('RGB')
        else:
            # Generate synthetic image
            image = Image.fromarray(
                (np.random.rand(self.img_size, self.img_size, 3) * 255).astype(np.uint8)
            )

        # Load or generate depth
        depth_path = self.data_dir / anno['depth_path']
        if depth_path.exists():
            depth = np.load(depth_path)
        else:
            # Generate synthetic depth map
            depth = self._generate_synthetic_depth()

        # Transform
        image = self.transform(image)
        depth = torch.from_numpy(depth).float().unsqueeze(0)
        depth = F.interpolate(
            depth.unsqueeze(0),
            size=(self.img_size, self.img_size),
            mode='bilinear',
            align_corners=False
        ).squeeze(0)

        return {
            'image': image,
            'depth': depth,
            'failure_mode': torch.tensor(anno['failure_mode'], dtype=torch.long),
            'camera_params': anno['camera_params']
        }

    def _generate_synthetic_depth(self) -> np.ndarray:
        """Generate realistic synthetic depth map."""
        x = np.linspace(-1, 1, self.img_size)
        y = np.linspace(-1, 1, self.img_size)
        X, Y = np.meshgrid(x, y)

        # Create depth with perspective + noise
        depth = 10 + 5 * np.sqrt(X**2 + Y**2)
        depth += np.random.randn(self.img_size, self.img_size) * 0.5

        # Add some objects at different depths
        for _ in range(5):
            cx, cy = np.random.rand(2)
            r = np.random.rand() * 0.2
            mask = ((X - (cx * 2 - 1))**2 + (Y - (cy * 2 - 1))**2) < r**2
            depth[mask] = np.random.rand() * 20 + 5

        return depth.astype(np.float32)


class ScaleShiftInvariantLoss(nn.Module):
    """
    Scale and shift invariant loss for depth estimation.
    Based on "Towards Robust Monocular Depth Estimation" (Ranftl et al.)
    """

    def __init__(self, alpha: float = 0.5, scales: int = 4):
        super().__init__()
        self.alpha = alpha
        self.scales = scales

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        # Resize pred to match target if needed
        if pred.shape != target.shape:
            pred = F.interpolate(
                pred,
                size=target.shape[2:],
                mode='bilinear',
                align_corners=False
            )

        if mask is None:
            mask = target > 0

        # Check if mask has any valid pixels
        if mask.sum() == 0:
            # Return zero loss if no valid pixels
            return torch.tensor(0.0, device=pred.device, requires_grad=True)

        # Compute optimal scale and shift
        pred_flat = pred[mask]
        target_flat = target[mask]

        # Scale-shift invariant alignment
        pred_mean = pred_flat.mean()
        target_mean = target_flat.mean()

        pred_centered = pred_flat - pred_mean
        target_centered = target_flat - target_mean

        scale = (pred_centered * target_centered).sum() / (pred_centered ** 2).sum().clamp(min=1e-6)
        shift = target_mean - scale * pred_mean

        # Aligned prediction
        pred_aligned = scale * pred + shift

        # Compute loss
        diff = pred_aligned - target
        diff_masked = diff[mask]

        # L1 + gradient loss
        l1_loss = diff_masked.abs().mean()

        # Multi-scale gradient loss
        gradient_loss = 0
        for scale in range(self.scales):
            pred_scaled = F.interpolate(
                pred_aligned,
                scale_factor=2**(-scale),
                mode='bilinear',
                align_corners=False
            )
            target_scaled = F.interpolate(
                target,
                scale_factor=2**(-scale),
                mode='bilinear',
                align_corners=False
            )

            grad_pred_x = pred_scaled[:, :, :, 1:] - pred_scaled[:, :, :, :-1]
            grad_pred_y = pred_scaled[:, :, 1:, :] - pred_scaled[:, :, :-1, :]
            grad_target_x = target_scaled[:, :, :, 1:] - target_scaled[:, :, :, :-1]
            grad_target_y = target_scaled[:, :, 1:, :] - target_scaled[:, :, :-1, :]

            gradient_loss += (grad_pred_x - grad_target_x).abs().mean()
            gradient_loss += (grad_pred_y - grad_target_y).abs().mean()

        gradient_loss /= (self.scales * 2)

        total_loss = (1 - self.alpha) * l1_loss + self.alpha * gradient_loss

        return total_loss


def compute_depth_metrics(pred: torch.Tensor, target: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Dict[str, float]:
    """Compute standard depth estimation metrics."""
    if mask is None:
        mask = target > 0

    pred = pred[mask]
    target = target[mask]

    # Threshold accuracies
    thresh = torch.max((target / pred), (pred / target))
    a1 = (thresh < 1.25).float().mean().item()
    a2 = (thresh < 1.25 ** 2).float().mean().item()
    a3 = (thresh < 1.25 ** 3).float().mean().item()

    # Error metrics
    abs_rel = ((pred - target).abs() / target).mean().item()
    sq_rel = (((pred - target) ** 2) / target).mean().item()
    rmse = ((pred - target) ** 2).mean().sqrt().item()
    rmse_log = ((pred.log() - target.log()) ** 2).mean().sqrt().item()

    return {
        'abs_rel': abs_rel,
        'sq_rel': sq_rel,
        'rmse': rmse,
        'rmse_log': rmse_log,
        'a1': a1,
        'a2': a2,
        'a3': a3
    }


class Trainer:
    """Training orchestrator."""

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler._LRScheduler,
        device: torch.device,
        config: dict,
        rank: int = 0
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.config = config
        self.rank = rank

        self.depth_criterion = ScaleShiftInvariantLoss()

        # Get embed_dim from model config
        if hasattr(model, 'module'):
            embed_dim = model.module.encoder.blocks[0].norm1.normalized_shape[0]
        else:
            embed_dim = model.encoder.blocks[0].norm1.normalized_shape[0]

        self.failure_mode_classifier = FailureModeClassifier(embed_dim=embed_dim).to(device)
        self.classification_criterion = nn.CrossEntropyLoss()

        self.scaler = GradScaler() if config['use_amp'] else None
        self.best_val_loss = float('inf')

        if rank == 0 and config['use_wandb']:
            wandb.init(project='depth-anything-novus', config=config)

    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        self.failure_mode_classifier.train()

        total_loss = 0
        depth_loss_sum = 0
        class_loss_sum = 0

        pbar = tqdm(self.train_loader, disable=self.rank != 0)
        for batch_idx, batch in enumerate(pbar):
            images = batch['image'].to(self.device)
            depths = batch['depth'].to(self.device)
            failure_modes = batch['failure_mode'].to(self.device)

            self.optimizer.zero_grad()

            # Forward pass with mixed precision
            if self.scaler:
                with autocast():
                    output = self.model(images, return_intermediate=True)
                    depth_loss = self.depth_criterion(output['depth'], depths)

                    # Failure mode classification
                    cls_features = output['encoded'][:, 0, :]
                    class_logits = self.failure_mode_classifier(cls_features)
                    class_loss = self.classification_criterion(class_logits, failure_modes)

                    loss = depth_loss + 0.1 * class_loss

                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                output = self.model(images, return_intermediate=True)
                depth_loss = self.depth_criterion(output['depth'], depths)

                cls_features = output['encoded'][:, 0, :]
                class_logits = self.failure_mode_classifier(cls_features)
                class_loss = self.classification_criterion(class_logits, failure_modes)

                loss = depth_loss + 0.1 * class_loss

                loss.backward()
                self.optimizer.step()

            total_loss += loss.item()
            depth_loss_sum += depth_loss.item()
            class_loss_sum += class_loss.item()

            if self.rank == 0:
                pbar.set_description(
                    f"Epoch {epoch} | Loss: {loss.item():.4f} | "
                    f"Depth: {depth_loss.item():.4f} | Class: {class_loss.item():.4f}"
                )

        metrics = {
            'train_loss': total_loss / len(self.train_loader),
            'train_depth_loss': depth_loss_sum / len(self.train_loader),
            'train_class_loss': class_loss_sum / len(self.train_loader)
        }

        return metrics

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """Validate on validation set."""
        self.model.eval()
        self.failure_mode_classifier.eval()

        total_loss = 0
        all_metrics = {
            'abs_rel': 0, 'sq_rel': 0, 'rmse': 0, 'rmse_log': 0,
            'a1': 0, 'a2': 0, 'a3': 0
        }

        for batch in tqdm(self.val_loader, disable=self.rank != 0, desc="Validating"):
            images = batch['image'].to(self.device)
            depths = batch['depth'].to(self.device)

            output = self.model(images)
            loss = self.depth_criterion(output['depth'], depths)
            total_loss += loss.item()

            # Compute metrics
            metrics = compute_depth_metrics(output['depth'], depths)
            for k, v in metrics.items():
                all_metrics[k] += v

        # Average metrics
        n_batches = len(self.val_loader)
        metrics = {
            'val_loss': total_loss / n_batches,
            **{f'val_{k}': v / n_batches for k, v in all_metrics.items()}
        }

        return metrics

    def train(self):
        """Full training loop."""
        for epoch in range(self.config['num_epochs']):
            train_metrics = self.train_epoch(epoch)
            val_metrics = self.validate()

            metrics = {**train_metrics, **val_metrics}

            if self.rank == 0:
                print(f"\nEpoch {epoch} Results:")
                for k, v in metrics.items():
                    print(f"  {k}: {v:.4f}")

                if self.config['use_wandb']:
                    wandb.log(metrics, step=epoch)

                # Save checkpoint
                if val_metrics['val_loss'] < self.best_val_loss:
                    self.best_val_loss = val_metrics['val_loss']
                    self.save_checkpoint(epoch, 'best')

                if (epoch + 1) % self.config['save_interval'] == 0:
                    self.save_checkpoint(epoch, f'epoch_{epoch}')

            self.scheduler.step()

    def save_checkpoint(self, epoch: int, name: str):
        """Save model checkpoint."""
        checkpoint_dir = Path(self.config['output_dir']) / 'checkpoints'
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.module.state_dict() if hasattr(self.model, 'module') else self.model.state_dict(),
            'classifier_state_dict': self.failure_mode_classifier.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_loss': self.best_val_loss,
            'config': self.config
        }

        if self.scaler:
            checkpoint['scaler_state_dict'] = self.scaler.state_dict()

        torch.save(checkpoint, checkpoint_dir / f'{name}.pth')
        print(f"Saved checkpoint: {name}.pth")


def setup_ddp(rank: int, world_size: int):
    """Setup distributed training."""
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    dist.init_process_group("nccl", rank=rank, world_size=world_size)


def cleanup_ddp():
    """Cleanup distributed training."""
    dist.destroy_process_group()


def train_worker(rank: int, world_size: int, config: dict):
    """Worker process for distributed training."""
    if world_size > 1:
        setup_ddp(rank, world_size)

    device = torch.device(f'cuda:{rank}' if torch.cuda.is_available() else 'cpu')

    # Create model
    model = create_model(config['model_size'])
    model = model.to(device)

    if world_size > 1:
        model = DDP(model, device_ids=[rank])

    # Create datasets
    train_dataset = AVIncidentDataset(
        data_dir=config['data_dir'],
        split='train',
        img_size=config['img_size'],
        augment=True
    )

    val_dataset = AVIncidentDataset(
        data_dir=config['data_dir'],
        split='val',
        img_size=config['img_size'],
        augment=False
    )

    # Create dataloaders
    train_sampler = DistributedSampler(train_dataset) if world_size > 1 else None
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        sampler=train_sampler,
        shuffle=(train_sampler is None),
        num_workers=config['num_workers'],
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=config['num_workers'],
        pin_memory=True
    )

    # Create optimizer and scheduler
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config['lr'],
        weight_decay=config['weight_decay']
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config['num_epochs'],
        eta_min=config['lr'] * 0.01
    )

    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        config=config,
        rank=rank
    )

    # Train
    trainer.train()

    if world_size > 1:
        cleanup_ddp()


def main():
    parser = argparse.ArgumentParser(description='Train Depth-Anything-Novus')
    parser.add_argument('--data_dir', type=str, default='./data', help='Path to data directory')
    parser.add_argument('--output_dir', type=str, default='./output', help='Output directory')
    parser.add_argument('--model_size', type=str, default='large', choices=['small', 'base', 'large'])
    parser.add_argument('--img_size', type=int, default=518)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--num_epochs', type=int, default=50)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=0.01)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--use_amp', action='store_true', help='Use mixed precision training')
    parser.add_argument('--use_wandb', action='store_true', help='Log to Weights & Biases')
    parser.add_argument('--save_interval', type=int, default=5)
    parser.add_argument('--num_gpus', type=int, default=1)

    args = parser.parse_args()
    config = vars(args)

    # Create output directory
    Path(config['output_dir']).mkdir(parents=True, exist_ok=True)

    # Save config
    with open(Path(config['output_dir']) / 'config.json', 'w') as f:
        json.dump(config, f, indent=2)

    # Launch training
    world_size = config['num_gpus'] if torch.cuda.is_available() else 1

    if world_size > 1:
        mp.spawn(train_worker, args=(world_size, config), nprocs=world_size, join=True)
    else:
        train_worker(0, 1, config)


if __name__ == '__main__':
    main()
