"""
Inference Server for Depth-Anything-Novus

FastAPI server providing:
- Single image depth estimation
- Batch processing
- 3D scene reconstruction
- Failure mode classification
- Real-time WebSocket streaming
"""

from fastapi import FastAPI, File, UploadFile, WebSocket, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel
from typing import List, Optional, Dict
import torch
import numpy as np
from PIL import Image
import io
import base64
import asyncio
import json
import uuid
from pathlib import Path
import time
import logging
import traceback

from model import create_model, FailureModeClassifier
from utils.scene_reconstruction import SceneReconstructor
from utils.depth_processing import DepthProcessor

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize app
app = FastAPI(
    title="Depth-Anything-Novus API",
    description="Metric depth estimation and forensic analysis for AV incidents",
    version="1.0.0"
)

# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model storage
class ModelManager:
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.classifier = None
        self.scene_reconstructor = None
        self.depth_processor = None
        self.is_loaded = False

    def load_models(self, checkpoint_path: Optional[str] = None):
        """Load models into memory."""
        try:
            logger.info(f"Loading models on device: {self.device}")

            # Determine model size based on available memory
            if torch.cuda.is_available():
                gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
                model_size = 'large' if gpu_memory > 16 else 'base' if gpu_memory > 8 else 'small'
            else:
                model_size = 'small'  # Use small model on CPU

            logger.info(f"Creating {model_size} model")
            self.model = create_model(model_size)

            if checkpoint_path and Path(checkpoint_path).exists():
                logger.info(f"Loading checkpoint from {checkpoint_path}")
                try:
                    checkpoint = torch.load(checkpoint_path, map_location=self.device)
                    self.model.load_state_dict(checkpoint['model_state_dict'])
                    logger.info("Checkpoint loaded successfully")
                except Exception as e:
                    logger.warning(f"Failed to load checkpoint: {e}. Using random weights.")

            self.model = self.model.to(self.device)
            self.model.eval()

            # Get embed_dim from model
            embed_dim = self.model.encoder.blocks[0].norm1.normalized_shape[0]
            logger.info(f"Model embed_dim: {embed_dim}")

            # Load classifier
            logger.info("Loading failure mode classifier")
            self.classifier = FailureModeClassifier(embed_dim=embed_dim).to(self.device)
            if checkpoint_path and Path(checkpoint_path).exists():
                try:
                    self.classifier.load_state_dict(checkpoint['classifier_state_dict'])
                except Exception as e:
                    logger.warning(f"Failed to load classifier weights: {e}")
            self.classifier.eval()

            # Initialize utilities
            self.scene_reconstructor = SceneReconstructor(device=self.device)
            self.depth_processor = DepthProcessor()

            self.is_loaded = True
            logger.info("Models loaded successfully")

        except Exception as e:
            logger.error(f"Failed to load models: {e}")
            logger.error(traceback.format_exc())
            raise

    @torch.no_grad()
    def predict_depth(self, image: np.ndarray) -> Dict:
        """Predict depth from image."""
        if not self.is_loaded:
            raise RuntimeError("Models not loaded. Call load_models() first.")

        try:
            # Validate input
            if not isinstance(image, np.ndarray):
                raise ValueError(f"Expected numpy array, got {type(image)}")

            if image.ndim != 3 or image.shape[2] != 3:
                raise ValueError(f"Expected RGB image (H, W, 3), got shape {image.shape}")

            logger.debug(f"Processing image of shape {image.shape}")

            # Preprocess
            image_tensor = self.depth_processor.preprocess_image(image)
            image_tensor = image_tensor.unsqueeze(0).to(self.device)

            # Inference
            start_time = time.time()
            output = self.model(image_tensor, return_intermediate=True)
            inference_time = time.time() - start_time

            logger.debug(f"Inference completed in {inference_time:.3f}s")

            # Post-process depth
            depth_map = output['depth'].squeeze().cpu().numpy()
            depth_map = self.depth_processor.post_process_depth(depth_map)

            # Classify failure mode
            cls_features = output['encoded'][:, 0, :]
            class_logits = self.classifier(cls_features)
            failure_probs = torch.softmax(class_logits, dim=-1).squeeze().cpu().numpy()

            return {
                'depth_map': depth_map,
                'relative_depth': output['relative_depth'].squeeze().cpu().numpy(),
                'scale': output['scale'].item(),
                'shift': output['shift'].item(),
                'failure_mode_probs': failure_probs,
                'inference_time': inference_time
            }

        except Exception as e:
            logger.error(f"Error during depth prediction: {e}")
            logger.error(traceback.format_exc())
            raise

    @torch.no_grad()
    def reconstruct_scene(self, image: np.ndarray, depth_map: np.ndarray, camera_params: Dict) -> Dict:
        """Reconstruct 3D scene from depth map."""
        return self.scene_reconstructor.reconstruct(image, depth_map, camera_params)


# Global model manager
model_manager = ModelManager()


# Request/Response models
class DepthRequest(BaseModel):
    image_base64: str
    camera_params: Optional[Dict] = None
    return_visualization: bool = True


class DepthResponse(BaseModel):
    depth_map_base64: str
    depth_stats: Dict
    failure_mode: Dict
    inference_time: float
    visualization_base64: Optional[str] = None


class SceneReconstructionRequest(BaseModel):
    image_base64: str
    depth_map_base64: Optional[str] = None
    camera_params: Dict


class SceneReconstructionResponse(BaseModel):
    point_cloud: List[List[float]]
    mesh: Optional[Dict] = None
    statistics: Dict


class BatchDepthRequest(BaseModel):
    images: List[str]  # List of base64 encoded images
    camera_params: Optional[Dict] = None


# Endpoints
@app.on_event("startup")
async def startup_event():
    """Load models on startup."""
    try:
        # Look for checkpoint in standard locations
        checkpoint_paths = [
            Path("weights/checkpoints/best.pth"),
            Path("../python/weights/checkpoints/best.pth"),
            Path("./python/weights/checkpoints/best.pth"),
        ]

        checkpoint_path = None
        for path in checkpoint_paths:
            if path.exists():
                checkpoint_path = str(path)
                logger.info(f"Found checkpoint at {checkpoint_path}")
                break

        model_manager.load_models(checkpoint_path)
    except Exception as e:
        logger.error(f"Failed to load models on startup: {e}")
        logger.warning("Server started but models are not loaded")


@app.get("/")
async def root():
    """Health check endpoint."""
    return {
        "status": "running",
        "model_loaded": model_manager.is_loaded,
        "device": str(model_manager.device)
    }


@app.get("/health")
async def health():
    """Detailed health check."""
    return {
        "status": "healthy",
        "models": {
            "depth_model": model_manager.model is not None,
            "classifier": model_manager.classifier is not None,
            "scene_reconstructor": model_manager.scene_reconstructor is not None
        },
        "device": str(model_manager.device),
        "cuda_available": torch.cuda.is_available(),
        "gpu_memory": torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else 0
    }


@app.post("/api/depth/predict", response_model=DepthResponse)
async def predict_depth(request: DepthRequest):
    """Predict depth from single image."""
    try:
        logger.info("Received depth prediction request")

        # Decode image
        try:
            image_bytes = base64.b64decode(request.image_base64)
            image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
            image_np = np.array(image)
            logger.debug(f"Decoded image shape: {image_np.shape}")
        except Exception as e:
            logger.error(f"Failed to decode image: {e}")
            raise HTTPException(status_code=400, detail=f"Invalid image data: {str(e)}")

        # Predict
        result = model_manager.predict_depth(image_np)

        # Encode depth map
        depth_map_bytes = io.BytesIO()
        depth_image = Image.fromarray((result['depth_map'] / result['depth_map'].max() * 255).astype(np.uint8))
        depth_image.save(depth_map_bytes, format='PNG')
        depth_map_base64 = base64.b64encode(depth_map_bytes.getvalue()).decode()

        # Compute statistics
        depth_stats = {
            'min': float(result['depth_map'].min()),
            'max': float(result['depth_map'].max()),
            'mean': float(result['depth_map'].mean()),
            'median': float(np.median(result['depth_map'])),
            'std': float(result['depth_map'].std()),
            'scale': result['scale'],
            'shift': result['shift']
        }

        # Failure mode classification
        failure_modes = ['sensor_occlusion', 'depth_ambiguity', 'dynamic_object',
                        'static_obstacle', 'emergency_braking', 'lane_departure']
        failure_mode_dict = {
            mode: float(prob)
            for mode, prob in zip(failure_modes, result['failure_mode_probs'])
        }
        failure_mode_dict['predicted'] = failure_modes[np.argmax(result['failure_mode_probs'])]

        # Generate visualization if requested
        visualization_base64 = None
        if request.return_visualization:
            viz = model_manager.depth_processor.create_depth_visualization(
                image_np, result['depth_map']
            )
            viz_bytes = io.BytesIO()
            Image.fromarray(viz).save(viz_bytes, format='PNG')
            visualization_base64 = base64.b64encode(viz_bytes.getvalue()).decode()

        return DepthResponse(
            depth_map_base64=depth_map_base64,
            depth_stats=depth_stats,
            failure_mode=failure_mode_dict,
            inference_time=result['inference_time'],
            visualization_base64=visualization_base64
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/depth/upload")
async def upload_and_predict(file: UploadFile = File(...)):
    """Upload image file and predict depth."""
    try:
        # Read image
        image_bytes = await file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        image_np = np.array(image)

        # Predict
        result = model_manager.predict_depth(image_np)

        # Encode depth map
        depth_map_bytes = io.BytesIO()
        depth_image = Image.fromarray((result['depth_map'] / result['depth_map'].max() * 255).astype(np.uint8))
        depth_image.save(depth_map_bytes, format='PNG')

        return StreamingResponse(
            io.BytesIO(depth_map_bytes.getvalue()),
            media_type="image/png",
            headers={"X-Inference-Time": str(result['inference_time'])}
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/batch/predict")
async def batch_predict(request: BatchDepthRequest, background_tasks: BackgroundTasks):
    """Process multiple images in batch."""
    try:
        batch_id = str(uuid.uuid4())
        results = []

        for idx, img_b64 in enumerate(request.images):
            # Decode image
            image_bytes = base64.b64decode(img_b64)
            image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
            image_np = np.array(image)

            # Predict
            result = model_manager.predict_depth(image_np)

            # Store result
            results.append({
                'index': idx,
                'depth_stats': {
                    'min': float(result['depth_map'].min()),
                    'max': float(result['depth_map'].max()),
                    'mean': float(result['depth_map'].mean())
                },
                'inference_time': result['inference_time']
            })

        return {
            'batch_id': batch_id,
            'num_images': len(request.images),
            'results': results,
            'total_time': sum(r['inference_time'] for r in results)
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/scene/reconstruct", response_model=SceneReconstructionResponse)
async def reconstruct_scene(request: SceneReconstructionRequest):
    """Reconstruct 3D scene from image and depth."""
    try:
        # Decode image
        image_bytes = base64.b64decode(request.image_base64)
        image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        image_np = np.array(image)

        # Get depth map
        if request.depth_map_base64:
            depth_bytes = base64.b64decode(request.depth_map_base64)
            depth_image = Image.open(io.BytesIO(depth_bytes))
            depth_map = np.array(depth_image).astype(np.float32)
        else:
            # Predict depth
            result = model_manager.predict_depth(image_np)
            depth_map = result['depth_map']

        # Reconstruct scene
        scene = model_manager.reconstruct_scene(
            image_np,
            depth_map,
            request.camera_params
        )

        return SceneReconstructionResponse(
            point_cloud=scene['point_cloud'].tolist(),
            mesh=scene.get('mesh'),
            statistics=scene['statistics']
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.websocket("/ws/stream")
async def websocket_endpoint(websocket: WebSocket):
    """WebSocket endpoint for real-time depth estimation streaming."""
    await websocket.accept()

    try:
        while True:
            # Receive image
            data = await websocket.receive_text()
            message = json.loads(data)

            if message['type'] == 'image':
                # Decode and process
                image_bytes = base64.b64decode(message['data'])
                image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
                image_np = np.array(image)

                # Predict
                result = model_manager.predict_depth(image_np)

                # Encode depth map
                depth_map_normalized = (result['depth_map'] / result['depth_map'].max() * 255).astype(np.uint8)
                depth_bytes = io.BytesIO()
                Image.fromarray(depth_map_normalized).save(depth_bytes, format='PNG')
                depth_map_base64 = base64.b64encode(depth_bytes.getvalue()).decode()

                # Send response
                response = {
                    'type': 'depth',
                    'data': depth_map_base64,
                    'stats': {
                        'min': float(result['depth_map'].min()),
                        'max': float(result['depth_map'].max()),
                        'mean': float(result['depth_map'].mean())
                    },
                    'inference_time': result['inference_time']
                }

                await websocket.send_text(json.dumps(response))

            elif message['type'] == 'ping':
                await websocket.send_text(json.dumps({'type': 'pong'}))

    except Exception as e:
        print(f"WebSocket error: {e}")
    finally:
        await websocket.close()


@app.get("/api/failure-modes")
async def get_failure_modes():
    """Get list of supported failure modes."""
    return {
        'failure_modes': [
            {
                'id': 0,
                'name': 'sensor_occlusion',
                'description': 'Camera or sensor occlusion by debris or weather'
            },
            {
                'id': 1,
                'name': 'depth_ambiguity',
                'description': 'Ambiguous depth in textureless or reflective regions'
            },
            {
                'id': 2,
                'name': 'dynamic_object',
                'description': 'Interaction with moving objects'
            },
            {
                'id': 3,
                'name': 'static_obstacle',
                'description': 'Misclassification of static obstacles'
            },
            {
                'id': 4,
                'name': 'emergency_braking',
                'description': 'Emergency braking scenario'
            },
            {
                'id': 5,
                'name': 'lane_departure',
                'description': 'Lane departure event'
            }
        ]
    }


@app.get("/api/metrics")
async def get_metrics():
    """Get inference metrics and statistics."""
    if not torch.cuda.is_available():
        return {'error': 'CUDA not available'}

    return {
        'gpu_memory_allocated': torch.cuda.memory_allocated() / 1e9,
        'gpu_memory_reserved': torch.cuda.memory_reserved() / 1e9,
        'device_name': torch.cuda.get_device_name(0),
        'device_capability': torch.cuda.get_device_capability(0)
    }


if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host='0.0.0.0', port=8000, log_level='info')
