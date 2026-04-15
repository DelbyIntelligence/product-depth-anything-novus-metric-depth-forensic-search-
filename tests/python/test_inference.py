"""Tests for inference API."""

import pytest
import sys
from pathlib import Path
import numpy as np
from PIL import Image
import io

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / 'python'))


def test_image_preprocessing():
    """Test image preprocessing pipeline."""
    from utils.depth_processing import DepthProcessor

    processor = DepthProcessor(img_size=518)

    # Create test image
    image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

    # Preprocess
    tensor = processor.preprocess_image(image)

    assert tensor.shape == (3, 518, 518)
    assert tensor.dtype == np.float32 or tensor.dtype == np.float64


def test_depth_postprocessing():
    """Test depth map post-processing."""
    from utils.depth_processing import DepthProcessor

    processor = DepthProcessor()

    # Create test depth map
    depth = np.random.rand(518, 518).astype(np.float32) * 50

    # Post-process
    processed = processor.post_process_depth(depth, bilateral_filter=True)

    assert processed.shape == depth.shape
    assert processed.dtype == np.float32


def test_depth_visualization():
    """Test depth visualization creation."""
    from utils.depth_processing import DepthProcessor

    processor = DepthProcessor()

    # Create test data
    image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    depth = np.random.rand(480, 640).astype(np.float32) * 50

    # Create visualization
    viz = processor.create_depth_visualization(image, depth)

    assert viz.shape == image.shape
    assert viz.dtype == np.uint8


def test_scene_reconstruction_camera_intrinsics():
    """Test camera intrinsics parsing."""
    from utils.scene_reconstruction import CameraIntrinsics

    params = {
        'focal_length': 721.5,
        'cx': 621,
        'cy': 187,
        'width': 1242,
        'height': 375
    }

    camera = CameraIntrinsics.from_dict(params)

    assert camera.fx == 721.5
    assert camera.fy == 721.5
    assert camera.cx == 621
    assert camera.cy == 187


def test_depth_to_pointcloud():
    """Test depth to point cloud conversion."""
    from utils.scene_reconstruction import SceneReconstructor, CameraIntrinsics

    reconstructor = SceneReconstructor()

    # Create test depth map
    depth = np.random.rand(100, 100).astype(np.float32) * 20 + 1

    camera = CameraIntrinsics(
        fx=500, fy=500, cx=50, cy=50,
        width=100, height=100
    )

    # Convert to point cloud
    pc = reconstructor.depth_to_pointcloud(depth, camera)

    assert pc.shape[1] == 3  # X, Y, Z
    assert pc.shape[0] <= depth.size  # Some points may be filtered


def test_depth_to_pointcloud_with_color():
    """Test depth to colored point cloud."""
    from utils.scene_reconstruction import SceneReconstructor, CameraIntrinsics

    reconstructor = SceneReconstructor()

    # Create test data
    depth = np.random.rand(100, 100).astype(np.float32) * 20 + 1
    color = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)

    camera = CameraIntrinsics(
        fx=500, fy=500, cx=50, cy=50,
        width=100, height=100
    )

    # Convert to colored point cloud
    pc = reconstructor.depth_to_pointcloud(depth, camera, color)

    assert pc.shape[1] == 6  # X, Y, Z, R, G, B


def test_scene_analysis():
    """Test scene analysis."""
    from utils.scene_reconstruction import SceneReconstructor, CameraIntrinsics

    reconstructor = SceneReconstructor()

    # Create test depth map
    depth = np.random.rand(200, 200).astype(np.float32) * 30 + 1

    camera = CameraIntrinsics(
        fx=500, fy=500, cx=100, cy=100,
        width=200, height=200
    )

    # Analyze scene
    analysis = reconstructor.analyze_scene(depth, camera)

    assert 'depth_stats' in analysis
    assert 'depth_histogram' in analysis
    assert analysis['depth_stats']['min'] > 0
    assert analysis['depth_stats']['max'] > analysis['depth_stats']['min']


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
