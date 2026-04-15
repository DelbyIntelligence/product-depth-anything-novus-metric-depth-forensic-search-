"""Tests for depth estimation model."""

import pytest
import torch
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / 'python'))

from model import (
    create_model,
    DepthAnythingNovus,
    FailureModeClassifier,
    PatchEmbedding,
    MultiHeadAttention,
    TransformerBlock,
)


class TestPatchEmbedding:
    def test_patch_embedding_shape(self):
        """Test patch embedding output shape."""
        patch_embed = PatchEmbedding(img_size=518, patch_size=14, embed_dim=1024)
        x = torch.randn(2, 3, 518, 518)
        output = patch_embed(x)

        expected_patches = (518 // 14) ** 2
        assert output.shape == (2, expected_patches, 1024)

    def test_patch_embedding_different_sizes(self):
        """Test patch embedding with different input sizes."""
        patch_embed = PatchEmbedding(img_size=224, patch_size=16, embed_dim=768)
        x = torch.randn(1, 3, 224, 224)
        output = patch_embed(x)

        expected_patches = (224 // 16) ** 2
        assert output.shape == (1, expected_patches, 768)


class TestMultiHeadAttention:
    def test_attention_shape(self):
        """Test multi-head attention output shape."""
        attn = MultiHeadAttention(embed_dim=1024, num_heads=16)
        x = torch.randn(2, 100, 1024)
        output = attn(x)

        assert output.shape == x.shape

    def test_attention_with_mask(self):
        """Test attention with mask."""
        attn = MultiHeadAttention(embed_dim=512, num_heads=8)
        x = torch.randn(1, 50, 512)
        mask = torch.ones(1, 1, 50, 50)
        mask[:, :, 25:, 25:] = 0

        output = attn(x, mask=mask)
        assert output.shape == x.shape


class TestTransformerBlock:
    def test_transformer_block(self):
        """Test transformer block forward pass."""
        block = TransformerBlock(embed_dim=768, num_heads=12)
        x = torch.randn(2, 196, 768)
        output = block(x)

        assert output.shape == x.shape


class TestDepthAnythingNovus:
    def test_model_creation(self):
        """Test model creation with different sizes."""
        for size in ['small', 'base', 'large']:
            model = create_model(size)
            assert isinstance(model, DepthAnythingNovus)

    def test_forward_pass(self):
        """Test full forward pass."""
        model = create_model('small')
        x = torch.randn(1, 3, 518, 518)

        output = model(x)

        assert 'depth' in output
        assert 'scale' in output
        assert 'shift' in output
        assert output['depth'].shape == (1, 1, 518, 518)

    def test_forward_with_intermediate(self):
        """Test forward pass with intermediate features."""
        model = create_model('small')
        x = torch.randn(1, 3, 518, 518)

        output = model(x, return_intermediate=True)

        assert 'depth' in output
        assert 'features' in output
        assert 'encoded' in output
        assert len(output['features']) == 4

    def test_estimate_depth_inference(self):
        """Test inference mode depth estimation."""
        model = create_model('small')
        model.eval()

        x = torch.randn(1, 3, 518, 518)
        depth = model.estimate_depth(x)

        assert depth.shape == (1, 1, 518, 518)
        assert depth.min() >= 0  # Depth should be non-negative

    def test_batch_processing(self):
        """Test batch processing."""
        model = create_model('small')
        x = torch.randn(4, 3, 518, 518)

        output = model(x)
        assert output['depth'].shape == (4, 1, 518, 518)

    def test_model_parameters(self):
        """Test model parameter count."""
        model = create_model('large')
        total_params = sum(p.numel() for p in model.parameters())

        # Large model should have around 340M parameters
        assert 300_000_000 < total_params < 400_000_000


class TestFailureModeClassifier:
    def test_classifier_output_shape(self):
        """Test failure mode classifier output shape."""
        classifier = FailureModeClassifier(embed_dim=1024, num_classes=6)
        features = torch.randn(4, 1024)

        logits = classifier(features)
        assert logits.shape == (4, 6)

    def test_classifier_probabilities(self):
        """Test classifier probability output."""
        classifier = FailureModeClassifier()
        features = torch.randn(1, 1024)

        logits = classifier(features)
        probs = torch.softmax(logits, dim=-1)

        assert torch.allclose(probs.sum(), torch.tensor(1.0), atol=1e-6)
        assert (probs >= 0).all() and (probs <= 1).all()


@pytest.mark.parametrize('img_size', [224, 384, 518])
def test_different_input_sizes(img_size):
    """Test model with different input sizes."""
    model = create_model('small')
    x = torch.randn(1, 3, img_size, img_size)

    output = model(x)
    assert output['depth'].shape[2:] == (img_size, img_size)


def test_model_device_compatibility():
    """Test model on different devices."""
    model = create_model('small')

    # CPU
    x_cpu = torch.randn(1, 3, 518, 518)
    output_cpu = model(x_cpu)
    assert output_cpu['depth'].device == torch.device('cpu')

    # CUDA (if available)
    if torch.cuda.is_available():
        model_cuda = model.cuda()
        x_cuda = x_cpu.cuda()
        output_cuda = model_cuda(x_cuda)
        assert output_cuda['depth'].device.type == 'cuda'


def test_model_eval_mode():
    """Test model in eval mode."""
    model = create_model('small')

    # Train mode
    model.train()
    x = torch.randn(2, 3, 518, 518)
    output_train = model(x)

    # Eval mode
    model.eval()
    with torch.no_grad():
        output_eval = model(x)

    # Outputs should be different due to dropout
    assert output_train['depth'].shape == output_eval['depth'].shape


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
