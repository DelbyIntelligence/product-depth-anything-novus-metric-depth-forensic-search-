"""
Unit tests for Depth-Anything-Novus model architecture.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))

import unittest
import torch
import numpy as np
from model import (
    PatchEmbedding,
    MultiHeadAttention,
    TransformerBlock,
    ViTEncoder,
    DPTDecoder,
    MetricScaleEstimator,
    DepthAnythingNovus,
    FailureModeClassifier,
    create_model
)


class TestPatchEmbedding(unittest.TestCase):
    """Test patch embedding layer."""

    def setUp(self):
        self.patch_embed = PatchEmbedding(img_size=224, patch_size=16, embed_dim=768)

    def test_forward_shape(self):
        """Test output shape."""
        x = torch.randn(2, 3, 224, 224)
        out = self.patch_embed(x)
        expected_patches = (224 // 16) ** 2
        self.assertEqual(out.shape, (2, expected_patches, 768))

    def test_different_sizes(self):
        """Test with different input sizes."""
        patch_embed = PatchEmbedding(img_size=518, patch_size=14, embed_dim=1024)
        x = torch.randn(1, 3, 518, 518)
        out = patch_embed(x)
        expected_patches = (518 // 14) ** 2
        self.assertEqual(out.shape, (1, expected_patches, 1024))


class TestMultiHeadAttention(unittest.TestCase):
    """Test multi-head attention."""

    def setUp(self):
        self.attn = MultiHeadAttention(embed_dim=768, num_heads=12)

    def test_forward_shape(self):
        """Test output shape matches input."""
        x = torch.randn(2, 196, 768)
        out = self.attn(x)
        self.assertEqual(out.shape, x.shape)

    def test_attention_with_mask(self):
        """Test attention with mask."""
        x = torch.randn(2, 196, 768)
        mask = torch.ones(2, 12, 196, 196)
        mask[:, :, :50, :50] = 0
        out = self.attn(x, mask)
        self.assertEqual(out.shape, x.shape)

    def test_gradient_flow(self):
        """Test gradient flow through attention."""
        x = torch.randn(2, 196, 768, requires_grad=True)
        out = self.attn(x)
        loss = out.sum()
        loss.backward()
        self.assertIsNotNone(x.grad)


class TestTransformerBlock(unittest.TestCase):
    """Test transformer block."""

    def setUp(self):
        self.block = TransformerBlock(embed_dim=768, num_heads=12)

    def test_forward_shape(self):
        """Test output shape."""
        x = torch.randn(2, 196, 768)
        out = self.block(x)
        self.assertEqual(out.shape, x.shape)

    def test_residual_connection(self):
        """Test residual connection."""
        x = torch.randn(2, 196, 768)
        out = self.block(x)
        # Output should be different from input due to transformations
        self.assertFalse(torch.allclose(x, out))


class TestViTEncoder(unittest.TestCase):
    """Test Vision Transformer encoder."""

    def setUp(self):
        self.encoder = ViTEncoder(
            img_size=224,
            patch_size=16,
            embed_dim=384,
            depth=12,
            num_heads=6
        )

    def test_forward_shape(self):
        """Test output shapes."""
        x = torch.randn(2, 3, 224, 224)
        encoded, features = self.encoder(x)

        # Encoded output includes cls token
        n_patches = (224 // 16) ** 2
        self.assertEqual(encoded.shape, (2, n_patches + 1, 384))

        # Should have intermediate features (depends on depth)
        self.assertGreater(len(features), 0)
        self.assertLessEqual(len(features), 4)

    def test_cls_token(self):
        """Test cls token is prepended."""
        x = torch.randn(1, 3, 224, 224)
        encoded, _ = self.encoder(x)
        # First token should be different from others (cls token)
        self.assertFalse(torch.allclose(encoded[:, 0, :], encoded[:, 1, :]))


class TestDPTDecoder(unittest.TestCase):
    """Test Dense Prediction Transformer decoder."""

    def setUp(self):
        self.decoder = DPTDecoder(embed_dim=384, decoder_dim=128, num_scales=4)
        self.encoder = ViTEncoder(
            img_size=224,
            patch_size=16,
            embed_dim=384,
            depth=12,
            num_heads=6
        )

    def test_forward_shape(self):
        """Test output depth map shape."""
        x = torch.randn(2, 3, 224, 224)
        _, features = self.encoder(x)

        depth = self.decoder(features)

        # Depth should be upsampled to reasonable size
        self.assertEqual(len(depth.shape), 4)
        self.assertEqual(depth.shape[0], 2)
        self.assertEqual(depth.shape[1], 1)  # Single channel depth

    def test_positive_depth(self):
        """Test depth values are positive."""
        x = torch.randn(1, 3, 224, 224)
        _, features = self.encoder(x)
        depth = self.decoder(features)

        # All depth values should be non-negative
        self.assertTrue((depth >= 0).all())


class TestMetricScaleEstimator(unittest.TestCase):
    """Test metric scale estimator."""

    def setUp(self):
        self.scale_estimator = MetricScaleEstimator(embed_dim=384)

    def test_forward_shape(self):
        """Test output shapes."""
        features = torch.randn(2, 197, 384)  # Including cls token
        scale, shift = self.scale_estimator(features)

        self.assertEqual(scale.shape, (2, 1))
        self.assertEqual(shift.shape, (2, 1))

    def test_positive_scale(self):
        """Test scale is always positive."""
        features = torch.randn(10, 197, 384)
        scale, _ = self.scale_estimator(features)

        # Scale should be positive
        self.assertTrue((scale > 0).all())


class TestDepthAnythingNovus(unittest.TestCase):
    """Test complete Depth-Anything-Novus model."""

    def setUp(self):
        self.model = create_model('small')

    def test_forward_shape(self):
        """Test output shapes."""
        x = torch.randn(2, 3, 518, 518)
        output = self.model(x)

        self.assertIn('depth', output)
        self.assertIn('relative_depth', output)
        self.assertIn('scale', output)
        self.assertIn('shift', output)

        # Check depth shape
        self.assertEqual(len(output['depth'].shape), 4)
        self.assertEqual(output['depth'].shape[0], 2)
        self.assertEqual(output['depth'].shape[1], 1)

    def test_return_intermediate(self):
        """Test returning intermediate features."""
        x = torch.randn(1, 3, 518, 518)
        output = self.model(x, return_intermediate=True)

        self.assertIn('features', output)
        self.assertIn('encoded', output)
        # Small model has 12 layers, so fewer features
        self.assertGreater(len(output['features']), 0)

    def test_estimate_depth(self):
        """Test convenience method."""
        x = torch.randn(1, 3, 518, 518)
        depth = self.model.estimate_depth(x)

        self.assertEqual(len(depth.shape), 4)
        self.assertEqual(depth.shape[1], 1)

    def test_metric_scale_application(self):
        """Test metric scale is properly applied."""
        x = torch.randn(2, 3, 518, 518)
        output = self.model(x)

        # Verify scale and shift are applied
        scale = output['scale']
        shift = output['shift']
        relative_depth = output['relative_depth']
        metric_depth = output['depth']

        # Manual computation
        expected = scale.view(-1, 1, 1, 1) * relative_depth + shift.view(-1, 1, 1, 1)

        self.assertTrue(torch.allclose(metric_depth, expected, atol=1e-5))


class TestFailureModeClassifier(unittest.TestCase):
    """Test failure mode classifier."""

    def setUp(self):
        self.classifier = FailureModeClassifier(embed_dim=384, num_classes=6)

    def test_forward_shape(self):
        """Test output shape."""
        features = torch.randn(4, 384)
        logits = self.classifier(features)

        self.assertEqual(logits.shape, (4, 6))

    def test_with_encoder_features(self):
        """Test with real encoder features."""
        encoder = ViTEncoder(embed_dim=384, depth=12, num_heads=6)
        x = torch.randn(2, 3, 518, 518)

        encoded, _ = encoder(x)
        cls_features = encoded[:, 0, :]

        logits = self.classifier(cls_features)
        self.assertEqual(logits.shape, (2, 6))

    def test_probability_output(self):
        """Test probability output after softmax."""
        features = torch.randn(10, 384)
        logits = self.classifier(features)
        probs = torch.softmax(logits, dim=-1)

        # Probabilities should sum to 1
        self.assertTrue(torch.allclose(probs.sum(dim=-1), torch.ones(10), atol=1e-5))


class TestModelFactory(unittest.TestCase):
    """Test model creation factory."""

    def test_create_small_model(self):
        """Test creating small model."""
        model = create_model('small')
        self.assertIsInstance(model, DepthAnythingNovus)

        # Check parameter count is reasonable
        num_params = sum(p.numel() for p in model.parameters())
        self.assertGreater(num_params, 1e6)  # At least 1M params
        self.assertLess(num_params, 50e6)    # Less than 50M params

    def test_create_base_model(self):
        """Test creating base model."""
        model = create_model('base')
        self.assertIsInstance(model, DepthAnythingNovus)

    def test_create_large_model(self):
        """Test creating large model."""
        model = create_model('large')
        self.assertIsInstance(model, DepthAnythingNovus)

        # Large model should have more parameters
        num_params = sum(p.numel() for p in model.parameters())
        self.assertGreater(num_params, 50e6)  # At least 50M params

    def test_invalid_model_size(self):
        """Test invalid model size raises error."""
        with self.assertRaises(KeyError):
            create_model('xlarge')


class TestModelGradients(unittest.TestCase):
    """Test gradient flow through model."""

    def setUp(self):
        self.model = create_model('small')

    def test_gradient_flow(self):
        """Test gradients flow through entire model."""
        x = torch.randn(1, 3, 518, 518, requires_grad=True)
        output = self.model(x)

        loss = output['depth'].sum()
        loss.backward()

        # Check input has gradients
        self.assertIsNotNone(x.grad)

        # Check key model parameters have gradients
        grad_count = 0
        for name, param in self.model.named_parameters():
            if param.requires_grad and param.grad is not None:
                grad_count += 1

        # At least most parameters should have gradients
        total_params = sum(1 for p in self.model.parameters() if p.requires_grad)
        self.assertGreater(grad_count, total_params * 0.5)


class TestModelDevice(unittest.TestCase):
    """Test model device handling."""

    def test_cpu_inference(self):
        """Test inference on CPU."""
        model = create_model('small')
        model.eval()

        x = torch.randn(1, 3, 518, 518)
        with torch.no_grad():
            output = model(x)

        self.assertEqual(output['depth'].device.type, 'cpu')

    @unittest.skipIf(not torch.cuda.is_available(), "CUDA not available")
    def test_cuda_inference(self):
        """Test inference on CUDA."""
        model = create_model('small').cuda()
        model.eval()

        x = torch.randn(1, 3, 518, 518).cuda()
        with torch.no_grad():
            output = model(x)

        self.assertEqual(output['depth'].device.type, 'cuda')


class TestModelSerialization(unittest.TestCase):
    """Test model save/load."""

    def test_state_dict_save_load(self):
        """Test saving and loading state dict."""
        model = create_model('small')

        # Get state dict
        state_dict = model.state_dict()

        # Create new model and load
        new_model = create_model('small')
        new_model.load_state_dict(state_dict)

        # Test both models produce same output
        x = torch.randn(1, 3, 518, 518)

        model.eval()
        new_model.eval()

        with torch.no_grad():
            out1 = model(x)
            out2 = new_model(x)

        self.assertTrue(torch.allclose(out1['depth'], out2['depth'], atol=1e-5))


if __name__ == '__main__':
    # Run tests with verbose output
    unittest.main(verbosity=2)
