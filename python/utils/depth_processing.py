"""
Depth Map Processing Utilities

Image preprocessing, depth map post-processing, and visualization.
"""

import numpy as np
import cv2
import torch
import torchvision.transforms as transforms
from typing import Tuple, Optional
from PIL import Image


class DepthProcessor:
    """Utilities for depth map processing and visualization."""

    def __init__(self, img_size: int = 518):
        self.img_size = img_size

        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def preprocess_image(self, image: np.ndarray) -> torch.Tensor:
        """
        Preprocess image for depth estimation.

        Args:
            image: RGB image (H, W, 3) as numpy array

        Returns:
            Preprocessed tensor (3, H, W)
        """
        # Convert to uint8 if needed for transform
        if image.dtype != np.uint8:
            image = (np.clip(image, 0, 1) * 255).astype(np.uint8)

        return self.transform(image)

    def post_process_depth(
        self,
        depth: np.ndarray,
        target_size: Optional[Tuple[int, int]] = None,
        bilateral_filter: bool = True
    ) -> np.ndarray:
        """
        Post-process depth map for better quality.

        Args:
            depth: Raw depth map (H, W)
            target_size: Optional target size (H, W)
            bilateral_filter: Whether to apply bilateral filtering

        Returns:
            Processed depth map
        """
        # Resize if needed
        if target_size is not None and depth.shape[:2] != target_size:
            depth = cv2.resize(depth, (target_size[1], target_size[0]), interpolation=cv2.INTER_LINEAR)

        # Apply bilateral filter to preserve edges while smoothing
        if bilateral_filter:
            # Normalize for filtering
            depth_normalized = (depth - depth.min()) / (depth.max() - depth.min() + 1e-8)
            depth_normalized = (depth_normalized * 255).astype(np.uint8)

            # Apply bilateral filter
            filtered = cv2.bilateralFilter(depth_normalized, d=9, sigmaColor=75, sigmaSpace=75)

            # Denormalize
            depth = filtered.astype(np.float32) / 255.0
            depth = depth * (depth.max() - depth.min()) + depth.min()

        return depth

    def create_depth_visualization(
        self,
        image: np.ndarray,
        depth: np.ndarray,
        colormap: int = cv2.COLORMAP_MAGMA
    ) -> np.ndarray:
        """
        Create visualization of depth map overlaid on image.

        Args:
            image: RGB image (H, W, 3)
            depth: Depth map (H, W)
            colormap: OpenCV colormap

        Returns:
            Visualization image (H, W, 3)
        """
        # Resize depth to match image if needed
        if depth.shape[:2] != image.shape[:2]:
            depth = cv2.resize(depth, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)

        # Normalize depth
        depth_normalized = (depth - depth.min()) / (depth.max() - depth.min() + 1e-8)
        depth_normalized = (depth_normalized * 255).astype(np.uint8)

        # Apply colormap
        depth_colored = cv2.applyColorMap(depth_normalized, colormap)
        depth_colored = cv2.cvtColor(depth_colored, cv2.COLOR_BGR2RGB)

        # Blend with original image
        alpha = 0.6
        visualization = cv2.addWeighted(image, alpha, depth_colored, 1 - alpha, 0)

        return visualization

    def create_depth_overlay(
        self,
        image: np.ndarray,
        depth: np.ndarray,
        alpha: float = 0.5
    ) -> np.ndarray:
        """
        Create side-by-side comparison of image and depth.

        Args:
            image: RGB image (H, W, 3)
            depth: Depth map (H, W)
            alpha: Transparency for overlay

        Returns:
            Combined visualization (H, W*2, 3)
        """
        # Resize depth to match image
        if depth.shape[:2] != image.shape[:2]:
            depth = cv2.resize(depth, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)

        # Create depth visualization
        depth_vis = self.create_depth_visualization(image, depth)

        # Concatenate horizontally
        combined = np.concatenate([image, depth_vis], axis=1)

        return combined

    def apply_colormap_custom(
        self,
        depth: np.ndarray,
        near_color: Tuple[int, int, int] = (255, 0, 0),
        far_color: Tuple[int, int, int] = (0, 0, 255)
    ) -> np.ndarray:
        """
        Apply custom color gradient to depth map.

        Args:
            depth: Depth map (H, W)
            near_color: RGB color for near regions
            far_color: RGB color for far regions

        Returns:
            Colored depth map (H, W, 3)
        """
        # Normalize depth
        depth_normalized = (depth - depth.min()) / (depth.max() - depth.min() + 1e-8)

        # Create color gradient
        colored = np.zeros((*depth.shape, 3), dtype=np.uint8)

        for i in range(3):
            colored[:, :, i] = (
                near_color[i] * (1 - depth_normalized) +
                far_color[i] * depth_normalized
            ).astype(np.uint8)

        return colored

    def compute_depth_edges(
        self,
        depth: np.ndarray,
        threshold: float = 0.5
    ) -> np.ndarray:
        """
        Detect depth discontinuities (edges).

        Args:
            depth: Depth map (H, W)
            threshold: Edge detection threshold

        Returns:
            Binary edge map (H, W)
        """
        # Compute gradients
        grad_x = np.abs(np.gradient(depth, axis=1))
        grad_y = np.abs(np.gradient(depth, axis=0))
        grad_mag = np.sqrt(grad_x**2 + grad_y**2)

        # Threshold
        edges = grad_mag > threshold

        return edges.astype(np.uint8) * 255

    def inpaint_invalid_regions(
        self,
        depth: np.ndarray,
        invalid_mask: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Inpaint invalid depth regions.

        Args:
            depth: Depth map (H, W)
            invalid_mask: Binary mask of invalid regions

        Returns:
            Inpainted depth map
        """
        if invalid_mask is None:
            invalid_mask = (depth <= 0) | np.isnan(depth) | np.isinf(depth)

        # Replace invalid values with valid mean temporarily
        depth_clean = depth.copy()
        valid_mask = ~invalid_mask
        if valid_mask.sum() > 0:
            mean_val = depth_clean[valid_mask].mean()
            depth_clean[invalid_mask] = mean_val
        else:
            # All invalid - just return zeros
            return np.zeros_like(depth)

        # Convert to uint8 for inpainting
        depth_min = depth_clean.min()
        depth_max = depth_clean.max()
        if depth_max - depth_min < 1e-8:
            return depth_clean

        depth_normalized = (depth_clean - depth_min) / (depth_max - depth_min + 1e-8)
        depth_uint8 = (depth_normalized * 255).astype(np.uint8)

        # Inpaint
        inpainted = cv2.inpaint(
            depth_uint8,
            invalid_mask.astype(np.uint8) * 255,
            inpaintRadius=3,
            flags=cv2.INPAINT_TELEA
        )

        # Denormalize
        inpainted = inpainted.astype(np.float32) / 255.0
        inpainted = inpainted * (depth_max - depth_min) + depth_min

        return inpainted

    def create_depth_comparison(
        self,
        depth_pred: np.ndarray,
        depth_gt: np.ndarray,
        image: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Create comparison visualization between predicted and ground truth depth.

        Args:
            depth_pred: Predicted depth (H, W)
            depth_gt: Ground truth depth (H, W)
            image: Optional RGB image (H, W, 3)

        Returns:
            Comparison visualization
        """
        # Normalize both depths to same range
        min_depth = min(depth_pred.min(), depth_gt.min())
        max_depth = max(depth_pred.max(), depth_gt.max())

        depth_pred_norm = (depth_pred - min_depth) / (max_depth - min_depth + 1e-8)
        depth_gt_norm = (depth_gt - min_depth) / (max_depth - min_depth + 1e-8)

        # Convert to uint8
        depth_pred_uint8 = (depth_pred_norm * 255).astype(np.uint8)
        depth_gt_uint8 = (depth_gt_norm * 255).astype(np.uint8)

        # Apply colormap
        depth_pred_colored = cv2.applyColorMap(depth_pred_uint8, cv2.COLORMAP_MAGMA)
        depth_gt_colored = cv2.applyColorMap(depth_gt_uint8, cv2.COLORMAP_MAGMA)

        # Compute error map
        error = np.abs(depth_pred - depth_gt)
        error_norm = (error - error.min()) / (error.max() - error.min() + 1e-8)
        error_uint8 = (error_norm * 255).astype(np.uint8)
        error_colored = cv2.applyColorMap(error_uint8, cv2.COLORMAP_JET)

        # Convert to RGB
        depth_pred_colored = cv2.cvtColor(depth_pred_colored, cv2.COLOR_BGR2RGB)
        depth_gt_colored = cv2.cvtColor(depth_gt_colored, cv2.COLOR_BGR2RGB)
        error_colored = cv2.cvtColor(error_colored, cv2.COLOR_BGR2RGB)

        # Concatenate
        if image is not None:
            # Resize to match depth
            if image.shape[:2] != depth_pred.shape[:2]:
                image = cv2.resize(image, (depth_pred.shape[1], depth_pred.shape[0]))

            row1 = np.concatenate([image, depth_gt_colored], axis=1)
            row2 = np.concatenate([depth_pred_colored, error_colored], axis=1)
            comparison = np.concatenate([row1, row2], axis=0)
        else:
            comparison = np.concatenate([depth_gt_colored, depth_pred_colored, error_colored], axis=1)

        return comparison

    def create_anaglyph_3d(
        self,
        image: np.ndarray,
        depth: np.ndarray,
        shift_amount: float = 0.05
    ) -> np.ndarray:
        """
        Create anaglyph 3D visualization (red-cyan).

        Args:
            image: RGB image (H, W, 3)
            depth: Depth map (H, W)
            shift_amount: Amount of horizontal shift based on depth

        Returns:
            Anaglyph image (H, W, 3)
        """
        # Resize depth to match image
        if depth.shape[:2] != image.shape[:2]:
            depth = cv2.resize(depth, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)

        # Normalize depth
        depth_normalized = (depth - depth.min()) / (depth.max() - depth.min() + 1e-8)

        # Compute shift for each pixel
        shift_pixels = (depth_normalized * shift_amount * image.shape[1]).astype(np.int32)

        # Create left and right views
        left_view = np.zeros_like(image)
        right_view = np.zeros_like(image)

        h, w = image.shape[:2]

        for y in range(h):
            for x in range(w):
                shift = shift_pixels[y, x]

                # Left view (shifted left)
                x_left = max(0, min(w - 1, x - shift // 2))
                left_view[y, x] = image[y, x_left]

                # Right view (shifted right)
                x_right = max(0, min(w - 1, x + shift // 2))
                right_view[y, x] = image[y, x_right]

        # Create anaglyph (red from left, cyan from right)
        anaglyph = np.zeros_like(image)
        anaglyph[:, :, 0] = left_view[:, :, 0]  # Red from left
        anaglyph[:, :, 1] = right_view[:, :, 1]  # Green from right
        anaglyph[:, :, 2] = right_view[:, :, 2]  # Blue from right

        return anaglyph
