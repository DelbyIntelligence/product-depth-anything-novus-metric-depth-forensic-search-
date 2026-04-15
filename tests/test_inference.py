"""
Unit tests for Depth-Anything-Novus inference server.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'python'))

import unittest
import torch
import numpy as np
from PIL import Image
import io
import base64
import json
from pathlib import Path


class TestDepthProcessor(unittest.TestCase):
    """Test depth processing utilities."""

    def setUp(self):
        from utils.depth_processing import DepthProcessor
        self.processor = DepthProcessor(img_size=256)

    def test_preprocess_image(self):
        """Test image preprocessing."""
        # Create test image
        image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

        # Preprocess
        tensor = self.processor.preprocess_image(image)

        # Check shape and type
        self.assertEqual(tensor.shape, (3, 256, 256))
        self.assertIsInstance(tensor, torch.Tensor)

    def test_post_process_depth(self):
        """Test depth post-processing."""
        depth = np.random.rand(256, 256).astype(np.float32) * 50

        # Post-process
        processed = self.processor.post_process_depth(depth)

        self.assertEqual(processed.shape, depth.shape)
        self.assertTrue(np.all(np.isfinite(processed)))

    def test_post_process_with_resize(self):
        """Test depth post-processing with resize."""
        depth = np.random.rand(256, 256).astype(np.float32) * 50

        # Post-process with resize
        processed = self.processor.post_process_depth(depth, target_size=(512, 512))

        self.assertEqual(processed.shape, (512, 512))

    def test_create_depth_visualization(self):
        """Test depth visualization creation."""
        image = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
        depth = np.random.rand(256, 256).astype(np.float32) * 50

        # Create visualization
        viz = self.processor.create_depth_visualization(image, depth)

        self.assertEqual(viz.shape, image.shape)
        self.assertEqual(viz.dtype, np.uint8)

    def test_create_depth_overlay(self):
        """Test side-by-side depth overlay."""
        image = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
        depth = np.random.rand(256, 256).astype(np.float32) * 50

        # Create overlay
        overlay = self.processor.create_depth_overlay(image, depth)

        # Should be twice as wide
        self.assertEqual(overlay.shape, (256, 512, 3))

    def test_compute_depth_edges(self):
        """Test depth edge detection."""
        # Create depth with discontinuity
        depth = np.ones((256, 256), dtype=np.float32) * 10
        depth[:, 128:] = 20  # Create edge in middle

        edges = self.processor.compute_depth_edges(depth, threshold=0.5)

        self.assertEqual(edges.shape, depth.shape)
        # Should detect edge around column 128
        self.assertGreater(edges[:, 127:129].sum(), 0)

    def test_inpaint_invalid_regions(self):
        """Test depth inpainting."""
        depth = np.random.rand(256, 256).astype(np.float32) * 50

        # Create invalid region
        invalid_mask = np.zeros_like(depth, dtype=bool)
        invalid_mask[100:150, 100:150] = True
        depth[invalid_mask] = 0

        # Inpaint
        inpainted = self.processor.inpaint_invalid_regions(depth, invalid_mask)

        self.assertEqual(inpainted.shape, depth.shape)
        # Inpainted region should have reasonable values
        self.assertGreater(inpainted[125, 125], 0)


class TestSceneReconstructor(unittest.TestCase):
    """Test 3D scene reconstruction."""

    def setUp(self):
        from utils.scene_reconstruction import SceneReconstructor, CameraIntrinsics
        self.reconstructor = SceneReconstructor()
        self.camera = CameraIntrinsics(
            fx=721.5,
            fy=721.5,
            cx=320,
            cy=240,
            width=640,
            height=480
        )

    def test_camera_from_dict(self):
        """Test creating camera from dict."""
        from utils.scene_reconstruction import CameraIntrinsics

        params = {
            'focal_length': 700,
            'width': 640,
            'height': 480
        }

        camera = CameraIntrinsics.from_dict(params)

        self.assertEqual(camera.fx, 700)
        self.assertEqual(camera.fy, 700)
        self.assertEqual(camera.width, 640)

    def test_depth_to_pointcloud(self):
        """Test depth to point cloud conversion."""
        # Create test depth map
        depth = np.random.rand(480, 640).astype(np.float32) * 20 + 5

        # Convert to point cloud
        points = self.reconstructor.depth_to_pointcloud(depth, self.camera)

        # Check output
        self.assertEqual(points.shape[1], 3)  # XYZ coordinates
        self.assertGreater(points.shape[0], 0)  # Should have points

    def test_depth_to_pointcloud_with_color(self):
        """Test point cloud with color."""
        depth = np.random.rand(480, 640).astype(np.float32) * 20 + 5
        color = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

        # Convert with color
        points = self.reconstructor.depth_to_pointcloud(depth, self.camera, color)

        self.assertEqual(points.shape[1], 6)  # XYZ + RGB

    def test_estimate_normals(self):
        """Test normal estimation."""
        # Create simple point cloud
        points = np.random.rand(100, 3).astype(np.float32) * 10

        normals = self.reconstructor._estimate_normals(points, k=5)

        self.assertEqual(normals.shape, points.shape)
        # Normals should be unit vectors
        norms = np.linalg.norm(normals, axis=1)
        self.assertTrue(np.allclose(norms, 1.0, atol=0.1))

    def test_segment_objects(self):
        """Test object segmentation."""
        # Create depth with multiple objects
        depth = np.ones((480, 640), dtype=np.float32) * 20

        # Add closer objects
        depth[100:200, 100:200] = 10
        depth[300:400, 400:500] = 15

        color = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

        # Segment
        result = self.reconstructor.segment_objects(depth, color, min_distance=2.0)

        self.assertIn('num_objects', result)
        self.assertIn('objects', result)
        self.assertGreater(result['num_objects'], 0)

    def test_analyze_scene(self):
        """Test scene analysis."""
        depth = np.random.rand(480, 640).astype(np.float32) * 50 + 5

        analysis = self.reconstructor.analyze_scene(depth, self.camera)

        self.assertIn('depth_stats', analysis)
        self.assertIn('ground_plane', analysis)
        self.assertIn('obstacles', analysis)

        # Check depth stats
        stats = analysis['depth_stats']
        self.assertIn('min', stats)
        self.assertIn('max', stats)
        self.assertIn('mean', stats)

    def test_reconstruct_full_pipeline(self):
        """Test full reconstruction pipeline."""
        image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        depth = np.random.rand(480, 640).astype(np.float32) * 50 + 5

        camera_params = {
            'fx': 721.5,
            'fy': 721.5,
            'cx': 320,
            'cy': 240,
            'width': 640,
            'height': 480
        }

        # Full reconstruction
        result = self.reconstructor.reconstruct(image, depth, camera_params)

        self.assertIn('point_cloud', result)
        self.assertIn('segmentation', result)
        self.assertIn('statistics', result)
        self.assertIn('camera', result)


class TestModelManager(unittest.TestCase):
    """Test model manager for inference."""

    def setUp(self):
        from inference import ModelManager
        self.manager = ModelManager()

    def test_model_initialization(self):
        """Test model manager initialization."""
        self.assertIsNone(self.manager.model)
        self.assertFalse(self.manager.is_loaded)

    def test_load_models(self):
        """Test loading models."""
        # Load without checkpoint
        self.manager.load_models()

        self.assertIsNotNone(self.manager.model)
        self.assertIsNotNone(self.manager.classifier)
        self.assertTrue(self.manager.is_loaded)

    def test_predict_depth(self):
        """Test depth prediction."""
        self.manager.load_models()

        # Create test image
        image = np.random.randint(0, 255, (518, 518, 3), dtype=np.uint8)

        # Predict
        result = self.manager.predict_depth(image)

        self.assertIn('depth_map', result)
        self.assertIn('scale', result)
        self.assertIn('shift', result)
        self.assertIn('failure_mode_probs', result)
        self.assertIn('inference_time', result)

        # Check shapes
        self.assertEqual(len(result['failure_mode_probs']), 6)

    def test_predict_without_loading(self):
        """Test prediction fails without loading models."""
        image = np.random.randint(0, 255, (518, 518, 3), dtype=np.uint8)

        with self.assertRaises(RuntimeError):
            self.manager.predict_depth(image)


class TestAPIRequests(unittest.TestCase):
    """Test API request/response models."""

    def test_depth_request_validation(self):
        """Test DepthRequest validation."""
        from inference import DepthRequest

        # Create valid base64 image
        image = Image.new('RGB', (100, 100), color='red')
        buffer = io.BytesIO()
        image.save(buffer, format='PNG')
        image_b64 = base64.b64encode(buffer.getvalue()).decode()

        # Create request
        request = DepthRequest(
            image_base64=image_b64,
            camera_params={'fx': 700},
            return_visualization=True
        )

        self.assertEqual(request.return_visualization, True)
        self.assertIsNotNone(request.camera_params)

    def test_scene_reconstruction_request(self):
        """Test SceneReconstructionRequest."""
        from inference import SceneReconstructionRequest

        # Create valid request
        image = Image.new('RGB', (100, 100), color='red')
        buffer = io.BytesIO()
        image.save(buffer, format='PNG')
        image_b64 = base64.b64encode(buffer.getvalue()).decode()

        request = SceneReconstructionRequest(
            image_base64=image_b64,
            camera_params={'fx': 700, 'fy': 700, 'cx': 320, 'cy': 240}
        )

        self.assertIsNotNone(request.camera_params)


class TestImageEncoding(unittest.TestCase):
    """Test image encoding/decoding."""

    def test_base64_encoding(self):
        """Test encoding image to base64."""
        # Create test image
        image = Image.new('RGB', (256, 256), color='blue')

        # Encode
        buffer = io.BytesIO()
        image.save(buffer, format='PNG')
        encoded = base64.b64encode(buffer.getvalue()).decode()

        # Decode
        decoded_bytes = base64.b64decode(encoded)
        decoded_image = Image.open(io.BytesIO(decoded_bytes))

        # Verify
        self.assertEqual(decoded_image.size, (256, 256))

    def test_numpy_to_image(self):
        """Test converting numpy to PIL Image."""
        # Create numpy array
        arr = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)

        # Convert to PIL
        image = Image.fromarray(arr)

        self.assertEqual(image.size, (256, 256))
        self.assertEqual(image.mode, 'RGB')

    def test_depth_map_encoding(self):
        """Test encoding depth map."""
        # Create depth map
        depth = np.random.rand(256, 256).astype(np.float32) * 50

        # Normalize and encode
        depth_normalized = (depth / depth.max() * 255).astype(np.uint8)
        depth_image = Image.fromarray(depth_normalized)

        # Encode to base64
        buffer = io.BytesIO()
        depth_image.save(buffer, format='PNG')
        encoded = base64.b64encode(buffer.getvalue()).decode()

        # Should be decodable
        self.assertIsInstance(encoded, str)
        self.assertGreater(len(encoded), 0)


class TestDataValidation(unittest.TestCase):
    """Test input validation and error handling."""

    def test_invalid_image_shape(self):
        """Test handling of invalid image shape."""
        from utils.depth_processing import DepthProcessor

        processor = DepthProcessor()

        # Invalid shape (grayscale)
        image = np.random.randint(0, 255, (256, 256), dtype=np.uint8)

        # Should handle gracefully or raise appropriate error
        try:
            tensor = processor.preprocess_image(image)
        except Exception as e:
            self.assertIsInstance(e, (ValueError, RuntimeError))

    def test_invalid_depth_values(self):
        """Test handling of invalid depth values."""
        from utils.depth_processing import DepthProcessor

        processor = DepthProcessor()

        # Depth with NaN and Inf
        depth = np.random.rand(256, 256).astype(np.float32)
        depth[50:100, 50:100] = np.nan
        depth[150:200, 150:200] = np.inf

        # Inpaint should handle invalid values
        inpainted = processor.inpaint_invalid_regions(depth)

        # Result should be finite
        self.assertTrue(np.all(np.isfinite(inpainted)))

    def test_empty_point_cloud(self):
        """Test handling of empty point cloud."""
        from utils.scene_reconstruction import SceneReconstructor, CameraIntrinsics

        reconstructor = SceneReconstructor()
        camera = CameraIntrinsics(fx=700, fy=700, cx=320, cy=240, width=640, height=480)

        # All zero depth (invalid)
        depth = np.zeros((480, 640), dtype=np.float32)

        points = reconstructor.depth_to_pointcloud(depth, camera)

        # Should return empty or minimal points
        self.assertLessEqual(points.shape[0], 100)


class TestPerformance(unittest.TestCase):
    """Test inference performance."""

    def test_inference_time(self):
        """Test inference completes in reasonable time."""
        import time
        from inference import ModelManager

        manager = ModelManager()
        manager.load_models()

        image = np.random.randint(0, 255, (518, 518, 3), dtype=np.uint8)

        # Warm up
        _ = manager.predict_depth(image)

        # Time inference
        start = time.time()
        result = manager.predict_depth(image)
        elapsed = time.time() - start

        # Should complete in under 5 seconds on CPU
        self.assertLess(elapsed, 5.0)
        self.assertIn('inference_time', result)

    def test_batch_processing(self):
        """Test batch processing efficiency."""
        from inference import ModelManager

        manager = ModelManager()
        manager.load_models()

        # Process multiple images
        images = [
            np.random.randint(0, 255, (518, 518, 3), dtype=np.uint8)
            for _ in range(3)
        ]

        results = []
        for img in images:
            result = manager.predict_depth(img)
            results.append(result)

        self.assertEqual(len(results), 3)
        # All should have valid outputs
        for result in results:
            self.assertIn('depth_map', result)


if __name__ == '__main__':
    # Run tests with verbose output
    unittest.main(verbosity=2)
