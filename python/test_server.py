"""
Simple test script to verify inference server works.
"""

import sys
import numpy as np
from PIL import Image
import io
import base64

# Import inference components
from inference import ModelManager

def test_model_manager():
    """Test ModelManager directly."""
    print("=== Testing ModelManager ===")

    # Initialize and load models
    manager = ModelManager()
    print(f"Device: {manager.device}")

    print("\nLoading models...")
    manager.load_models("python/weights/checkpoints/best.pth")
    print("✓ Models loaded")

    # Create test image
    print("\nGenerating test image...")
    test_image = np.random.randint(0, 255, (640, 480, 3), dtype=np.uint8)
    print(f"Image shape: {test_image.shape}")

    # Predict depth
    print("\nRunning inference...")
    result = manager.predict_depth(test_image)

    print(f"✓ Inference completed in {result['inference_time']:.3f}s")
    print(f"  Depth map shape: {result['depth_map'].shape}")
    print(f"  Depth range: {result['depth_map'].min():.2f} - {result['depth_map'].max():.2f}")
    print(f"  Scale: {result['scale']:.4f}")
    print(f"  Shift: {result['shift']:.4f}")

    # Check failure modes
    print("\nFailure mode probabilities:")
    failure_modes = ['sensor_occlusion', 'depth_ambiguity', 'dynamic_object',
                     'static_obstacle', 'emergency_braking', 'lane_departure']
    for mode, prob in zip(failure_modes, result['failure_mode_probs']):
        print(f"  {mode}: {prob:.3f}")

    print("\n=== All Tests Passed ===")


def test_base64_encoding():
    """Test base64 encoding/decoding."""
    print("\n=== Testing Base64 Encoding ===")

    # Create test image
    image = Image.new('RGB', (256, 256), color='blue')

    # Encode
    buffer = io.BytesIO()
    image.save(buffer, format='PNG')
    encoded = base64.b64encode(buffer.getvalue()).decode()
    print(f"✓ Encoded image ({len(encoded)} bytes)")

    # Decode
    decoded_bytes = base64.b64decode(encoded)
    decoded_image = Image.open(io.BytesIO(decoded_bytes))
    print(f"✓ Decoded image: {decoded_image.size}")


def test_scene_reconstruction():
    """Test 3D scene reconstruction."""
    print("\n=== Testing Scene Reconstruction ===")

    from utils.scene_reconstruction import SceneReconstructor, CameraIntrinsics

    reconstructor = SceneReconstructor()

    # Create test data
    depth = np.random.rand(480, 640).astype(np.float32) * 50 + 5
    image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

    camera_params = {
        'fx': 721.5,
        'fy': 721.5,
        'cx': 320,
        'cy': 240,
        'width': 640,
        'height': 480
    }

    # Reconstruct
    result = reconstructor.reconstruct(image, depth, camera_params)

    print(f"✓ Point cloud: {result['point_cloud'].shape[0]} points")
    print(f"✓ Segmentation: {result['segmentation']['num_objects']} objects")
    print(f"✓ Depth stats: min={result['statistics']['depth_stats']['min']:.2f}, "
          f"max={result['statistics']['depth_stats']['max']:.2f}")


def main():
    """Run all tests."""
    try:
        test_base64_encoding()
        test_scene_reconstruction()
        test_model_manager()

        print("\n" + "=" * 50)
        print("ALL TESTS PASSED!")
        print("=" * 50)
        print("\nThe inference server is ready to use.")
        print("Start with: python3 python/inference.py")

    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
