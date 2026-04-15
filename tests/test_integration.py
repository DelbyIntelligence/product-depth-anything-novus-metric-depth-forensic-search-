"""
Integration tests for the complete depth estimation pipeline.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))

import unittest
import numpy as np
from PIL import Image
import torch


class TestEndToEndPipeline(unittest.TestCase):
    """Test complete pipeline from image to depth."""

    def setUp(self):
        from model import create_model
        from utils.depth_processing import DepthProcessor

        self.model = create_model('small')
        self.model.eval()
        self.processor = DepthProcessor(img_size=518)

    def test_complete_pipeline(self):
        """Test complete depth estimation pipeline."""
        # Create synthetic image
        image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

        # Preprocess
        image_tensor = self.processor.preprocess_image(image)
        image_tensor = image_tensor.unsqueeze(0)

        # Inference
        with torch.no_grad():
            output = self.model(image_tensor)

        # Check output
        self.assertIn('depth', output)
        depth = output['depth']

        self.assertEqual(len(depth.shape), 4)
        self.assertEqual(depth.shape[0], 1)
        self.assertEqual(depth.shape[1], 1)

        # Verify depth values are reasonable
        depth_np = depth.squeeze().numpy()
        self.assertTrue(np.all(depth_np >= 0))
        self.assertTrue(np.all(np.isfinite(depth_np)))

    def test_pipeline_with_visualization(self):
        """Test pipeline with visualization generation."""
        from utils.depth_processing import DepthProcessor

        processor = DepthProcessor(img_size=518)

        # Create test image
        image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

        # Process
        image_tensor = processor.preprocess_image(image)
        image_tensor = image_tensor.unsqueeze(0)

        with torch.no_grad():
            output = self.model(image_tensor)

        depth = output['depth'].squeeze().numpy()

        # Resize depth to match image
        from PIL import Image as PILImage
        depth_resized = np.array(
            PILImage.fromarray(depth).resize((640, 480), PILImage.BILINEAR)
        )

        # Create visualization
        viz = processor.create_depth_visualization(image, depth_resized)

        self.assertEqual(viz.shape, image.shape)

    def test_pipeline_with_scene_reconstruction(self):
        """Test pipeline with 3D reconstruction."""
        from utils.scene_reconstruction import SceneReconstructor, CameraIntrinsics

        reconstructor = SceneReconstructor()

        # Create test data
        image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

        # Process
        image_tensor = self.processor.preprocess_image(image)
        image_tensor = image_tensor.unsqueeze(0)

        with torch.no_grad():
            output = self.model(image_tensor)

        depth = output['depth'].squeeze().numpy()

        # Resize to match image
        from PIL import Image as PILImage
        depth_resized = np.array(
            PILImage.fromarray(depth).resize((640, 480), PILImage.BILINEAR)
        )

        # Camera parameters
        camera = CameraIntrinsics(
            fx=721.5,
            fy=721.5,
            cx=320,
            cy=240,
            width=640,
            height=480
        )

        # Reconstruct
        points = reconstructor.depth_to_pointcloud(depth_resized, camera, image)

        self.assertGreater(points.shape[0], 0)
        self.assertEqual(points.shape[1], 6)  # XYZ + RGB

    def test_failure_mode_classification(self):
        """Test failure mode classification."""
        from model import FailureModeClassifier

        # Get encoder features
        image = np.random.randint(0, 255, (518, 518, 3), dtype=np.uint8)
        image_tensor = self.processor.preprocess_image(image)
        image_tensor = image_tensor.unsqueeze(0)

        with torch.no_grad():
            output = self.model(image_tensor, return_intermediate=True)

        # Classify
        embed_dim = output['encoded'].shape[-1]
        classifier = FailureModeClassifier(embed_dim=embed_dim, num_classes=6)
        classifier.eval()

        cls_features = output['encoded'][:, 0, :]

        with torch.no_grad():
            logits = classifier(cls_features)
            probs = torch.softmax(logits, dim=-1)

        # Check output
        self.assertEqual(probs.shape, (1, 6))
        self.assertTrue(torch.allclose(probs.sum(), torch.tensor(1.0), atol=1e-5))


class TestBatchProcessing(unittest.TestCase):
    """Test batch processing capabilities."""

    def setUp(self):
        from model import create_model

        self.model = create_model('small')
        self.model.eval()

    def test_batch_inference(self):
        """Test processing multiple images in batch."""
        from utils.depth_processing import DepthProcessor

        processor = DepthProcessor(img_size=518)

        # Create batch of images
        batch_size = 4
        images = [
            np.random.randint(0, 255, (518, 518, 3), dtype=np.uint8)
            for _ in range(batch_size)
        ]

        # Preprocess batch
        image_tensors = torch.stack([
            processor.preprocess_image(img) for img in images
        ])

        # Batch inference
        with torch.no_grad():
            output = self.model(image_tensors)

        # Check output shapes
        self.assertEqual(output['depth'].shape[0], batch_size)
        self.assertEqual(output['scale'].shape[0], batch_size)


class TestModelPersistence(unittest.TestCase):
    """Test model save/load for deployment."""

    def test_save_and_load_checkpoint(self):
        """Test saving and loading complete checkpoint."""
        import tempfile
        from pathlib import Path
        from model import create_model, FailureModeClassifier

        # Create models
        model = create_model('small')
        classifier = FailureModeClassifier(embed_dim=384, num_classes=6)

        # Create checkpoint
        checkpoint = {
            'epoch': 10,
            'model_state_dict': model.state_dict(),
            'classifier_state_dict': classifier.state_dict(),
        }

        # Save to temp file
        with tempfile.NamedTemporaryFile(suffix='.pth', delete=False) as f:
            temp_path = f.name
            torch.save(checkpoint, temp_path)

        try:
            # Load checkpoint
            loaded_checkpoint = torch.load(temp_path, map_location='cpu')

            # Create new models and load
            new_model = create_model('small')
            new_classifier = FailureModeClassifier(embed_dim=384, num_classes=6)

            new_model.load_state_dict(loaded_checkpoint['model_state_dict'])
            new_classifier.load_state_dict(loaded_checkpoint['classifier_state_dict'])

            # Test inference
            x = torch.randn(1, 3, 518, 518)

            model.eval()
            new_model.eval()

            with torch.no_grad():
                out1 = model(x)
                out2 = new_model(x)

            # Should produce identical outputs
            self.assertTrue(torch.allclose(out1['depth'], out2['depth'], atol=1e-5))

        finally:
            # Clean up
            Path(temp_path).unlink()


class TestErrorHandling(unittest.TestCase):
    """Test error handling and edge cases."""

    def test_invalid_image_size(self):
        """Test handling of non-standard image sizes."""
        from model import create_model
        from utils.depth_processing import DepthProcessor

        model = create_model('small')
        model.eval()
        processor = DepthProcessor(img_size=518)

        # Create odd-sized image
        image = np.random.randint(0, 255, (123, 456, 3), dtype=np.uint8)

        # Should handle resize gracefully
        image_tensor = processor.preprocess_image(image)
        image_tensor = image_tensor.unsqueeze(0)

        with torch.no_grad():
            output = model(image_tensor)

        self.assertIn('depth', output)

    def test_extreme_depth_values(self):
        """Test handling of extreme depth values in loss computation."""
        from train import ScaleShiftInvariantLoss

        criterion = ScaleShiftInvariantLoss()

        # Create prediction and target
        pred = torch.rand(2, 1, 256, 256) * 100
        target = torch.rand(2, 1, 256, 256) * 100

        # Compute loss
        loss = criterion(pred, target)

        # Loss should be finite
        self.assertTrue(torch.isfinite(loss))

    def test_empty_mask(self):
        """Test loss computation with all-invalid mask."""
        from train import ScaleShiftInvariantLoss

        criterion = ScaleShiftInvariantLoss()

        pred = torch.rand(2, 1, 256, 256)
        target = torch.zeros(2, 1, 256, 256)  # All invalid

        # Should handle gracefully or raise appropriate error
        try:
            loss = criterion(pred, target)
            # If it doesn't raise, loss should be zero or finite
            self.assertTrue(torch.isfinite(loss) or loss == 0)
        except (ZeroDivisionError, RuntimeError):
            # Acceptable to raise error for invalid input
            pass


if __name__ == '__main__':
    unittest.main(verbosity=2)
