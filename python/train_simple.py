"""
Simple training script to generate initial weights quickly.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
import sys

from model import create_model, FailureModeClassifier

def generate_synthetic_batch(batch_size=2, img_size=518):
    """Generate a synthetic batch of data."""
    images = torch.randn(batch_size, 3, img_size, img_size)
    depths = torch.rand(batch_size, 1, img_size, img_size) * 50 + 5
    failure_modes = torch.randint(0, 6, (batch_size,))
    return images, depths, failure_modes


def simple_loss(pred, target):
    """Simple L1 loss with resize."""
    if pred.shape != target.shape:
        pred = F.interpolate(pred, size=target.shape[2:], mode='bilinear', align_corners=False)
    return F.l1_loss(pred, target)


def main():
    print("=== Quick Training to Generate Weights ===")

    # Setup
    device = torch.device('cpu')  # Use CPU for simplicity
    model = create_model('small')
    model = model.to(device)

    # Get embed_dim for classifier
    embed_dim = model.encoder.blocks[0].norm1.normalized_shape[0]
    classifier = FailureModeClassifier(embed_dim=embed_dim, num_classes=6).to(device)

    print(f"Model size: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters")
    print(f"Embed dim: {embed_dim}")

    # Optimizer
    all_params = list(model.parameters()) + list(classifier.parameters())
    optimizer = torch.optim.Adam(all_params, lr=1e-4)

    # Train for a few steps
    num_steps = 10
    model.train()
    classifier.train()

    print(f"\nTraining for {num_steps} steps...")

    for step in range(num_steps):
        # Generate data
        images, depths, failure_modes = generate_synthetic_batch()
        images = images.to(device)
        depths = depths.to(device)
        failure_modes = failure_modes.to(device)

        # Forward
        optimizer.zero_grad()
        output = model(images, return_intermediate=True)

        # Compute losses
        depth_loss = simple_loss(output['depth'], depths)

        cls_features = output['encoded'][:, 0, :]
        class_logits = classifier(cls_features)
        class_loss = F.cross_entropy(class_logits, failure_modes)

        loss = depth_loss + 0.1 * class_loss

        # Backward
        loss.backward()
        optimizer.step()

        print(f"Step {step + 1}/{num_steps} | Loss: {loss.item():.4f} | "
              f"Depth: {depth_loss.item():.4f} | Class: {class_loss.item():.4f}")

    # Save checkpoint
    output_dir = Path("python/weights/checkpoints")
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        'epoch': 0,
        'model_state_dict': model.state_dict(),
        'classifier_state_dict': classifier.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'config': {
            'model_size': 'small',
            'embed_dim': embed_dim
        }
    }

    checkpoint_path = output_dir / 'best.pth'
    torch.save(checkpoint, checkpoint_path)
    print(f"\n✓ Saved checkpoint to {checkpoint_path}")

    # Also save to epoch_0
    torch.save(checkpoint, output_dir / 'epoch_0.pth')
    print(f"✓ Saved checkpoint to {output_dir / 'epoch_0.pth'}")

    # Test loading
    print("\nTesting checkpoint loading...")
    new_model = create_model('small')
    new_model.load_state_dict(checkpoint['model_state_dict'])
    print("✓ Checkpoint loads successfully")

    # Test inference
    print("\nTesting inference...")
    new_model.eval()
    with torch.no_grad():
        test_input = torch.randn(1, 3, 518, 518)
        test_output = new_model(test_input)
        print(f"✓ Inference works. Depth shape: {test_output['depth'].shape}")

    print("\n=== Training Complete ===")
    print(f"Weights saved to: {checkpoint_path}")
    print("Ready for inference!")


if __name__ == '__main__':
    main()
