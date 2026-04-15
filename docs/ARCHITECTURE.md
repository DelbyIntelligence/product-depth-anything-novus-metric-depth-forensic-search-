# Architecture Overview

## System Architecture

Depth-Anything-Novus is a full-stack ML platform designed for enterprise AV incident analysis.

```
┌──────────────────────────────────────────────────────────┐
│                    Client Layer                          │
│  React SPA │ 3D Viewer │ Real-time Dashboard            │
└────────────┬─────────────────────────────────────────────┘
             │ HTTPS / WSS
┌────────────┴─────────────────────────────────────────────┐
│                   API Gateway                            │
│  Nginx │ Rate Limiting │ Load Balancing                 │
└────────────┬─────────────────────────────────────────────┘
             │
┌────────────┴─────────────────────────────────────────────┐
│               Application Layer                          │
│  FastAPI │ WebSocket Server │ Background Workers        │
└────────────┬─────────────────────────────────────────────┘
             │
┌────────────┴─────────────────────────────────────────────┐
│                ML Inference Layer                        │
│  Model Server │ GPU Pool │ Batch Processor              │
└────────────┬─────────────────────────────────────────────┘
             │
┌────────────┴─────────────────────────────────────────────┐
│                  Storage Layer                           │
│  Model Weights │ Incident DB │ Object Storage           │
└──────────────────────────────────────────────────────────┘
```

## Component Details

### Frontend (React + TypeScript)

**Technology Stack:**
- React 18 with TypeScript
- React Router for navigation
- TanStack Query for data fetching
- Three.js for 3D visualization
- Tailwind CSS for styling

**Key Features:**
- Real-time depth estimation visualization
- Interactive 3D scene viewer
- Incident management dashboard
- WebSocket integration for streaming

**State Management:**
- React Query for server state
- Local component state with hooks
- WebSocket state management

### Backend (Python + FastAPI)

**Technology Stack:**
- FastAPI for API server
- PyTorch for ML inference
- Uvicorn as ASGI server
- WebSocket support

**API Design:**
- RESTful endpoints for CRUD operations
- WebSocket for real-time streaming
- Async/await for concurrent processing
- Background tasks for long-running jobs

**Key Endpoints:**
```
POST /api/depth/predict        - Single image analysis
POST /api/batch/predict        - Batch processing
POST /api/scene/reconstruct    - 3D reconstruction
WS   /ws/stream               - Real-time streaming
GET  /health                  - Health check
GET  /api/metrics             - System metrics
```

### ML Model Architecture

#### 1. Vision Transformer Encoder

```python
Input: RGB Image (3, 518, 518)
  ↓
Patch Embedding (14x14 patches)
  ↓
[CLS] + Position Embeddings
  ↓
24x Transformer Blocks
  - Multi-Head Self-Attention (16 heads)
  - Feed-Forward Network (4x expansion)
  - Layer Normalization
  ↓
Multi-scale Features [6, 12, 18, 24]
```

**Specifications:**
- Embedding dimension: 1024
- Number of layers: 24
- Attention heads: 16
- Parameters: ~307M

#### 2. Dense Prediction Transformer Decoder

```python
Multi-scale Features
  ↓
Feature Projection (1024 → 256)
  ↓
Hierarchical Fusion
  ↓
Refinement Blocks
  ↓
Depth Head (256 → 1)
  ↓
Output: Depth Map (1, 518, 518)
```

**Specifications:**
- Decoder dimension: 256
- Refinement stages: 4
- Upsampling: Bilinear interpolation
- Parameters: ~33M

#### 3. Metric Scale Estimator

```python
Global Features [CLS token]
  ↓
MLP (1024 → 512 → 256 → 2)
  ↓
Output: (scale, shift)
```

Converts relative depth to metric depth:
```
metric_depth = scale * relative_depth + shift
```

#### 4. Failure Mode Classifier

```python
Global Features [CLS token]
  ↓
MLP (1024 → 512 → 256 → 6)
  ↓
Output: Logits for 6 failure modes
```

**Classes:**
1. Sensor Occlusion
2. Depth Ambiguity
3. Dynamic Object
4. Static Obstacle
5. Emergency Braking
6. Lane Departure

### Training Pipeline

#### Data Flow

```
Dataset
  ↓
DataLoader (Multi-process)
  ↓
GPU Preprocessing
  ↓
Model Forward Pass
  ↓
Loss Computation
  - Scale-Shift Invariant Loss
  - Multi-scale Gradient Loss
  - Classification Loss
  ↓
Backward Pass
  ↓
Optimizer Step
  ↓
Checkpoint Saving
```

#### Distributed Training

- **Strategy**: DistributedDataParallel (DDP)
- **Communication**: NCCL backend
- **Gradient Sync**: All-reduce across GPUs
- **Mixed Precision**: FP16 with gradient scaling

#### Loss Functions

**1. Scale-Shift Invariant Loss**
```python
def ssi_loss(pred, target):
    # Compute optimal scale and shift
    pred_mean = pred.mean()
    target_mean = target.mean()
    
    scale = ((pred - pred_mean) * (target - target_mean)).sum() / \
            ((pred - pred_mean) ** 2).sum()
    shift = target_mean - scale * pred_mean
    
    # Aligned prediction
    pred_aligned = scale * pred + shift
    
    # L1 loss
    return (pred_aligned - target).abs().mean()
```

**2. Multi-scale Gradient Loss**
```python
def gradient_loss(pred, target, scales=[1, 2, 4, 8]):
    loss = 0
    for s in scales:
        pred_scaled = F.avg_pool2d(pred, s)
        target_scaled = F.avg_pool2d(target, s)
        
        # Compute gradients
        grad_x = torch.abs(pred_scaled[:, :, :, 1:] - pred_scaled[:, :, :, :-1])
        grad_y = torch.abs(pred_scaled[:, :, 1:, :] - pred_scaled[:, :, :-1, :])
        
        # ... similar for target
        
        loss += (grad_x - target_grad_x).abs().mean()
        loss += (grad_y - target_grad_y).abs().mean()
    
    return loss / (len(scales) * 2)
```

### 3D Scene Reconstruction

#### Point Cloud Generation

```python
def depth_to_pointcloud(depth, camera):
    h, w = depth.shape
    
    # Pixel grid
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    
    # Backproject
    x = (u - camera.cx) * depth / camera.fx
    y = (v - camera.cy) * depth / camera.fy
    z = depth
    
    # Stack and filter
    points = np.stack([x, y, z], axis=-1)
    valid = (z > 0) & (z < max_depth)
    
    return points[valid]
```

#### Ground Plane Detection

```python
def detect_ground_plane(points):
    # RANSAC plane fitting
    best_plane = None
    best_inliers = 0
    
    for iteration in range(100):
        # Sample 3 points
        sample = random.sample(points, 3)
        
        # Fit plane
        v1 = sample[1] - sample[0]
        v2 = sample[2] - sample[0]
        normal = np.cross(v1, v2)
        normal /= np.linalg.norm(normal)
        
        # Count inliers
        distances = np.abs(np.dot(points - sample[0], normal))
        inliers = distances < threshold
        
        if inliers.sum() > best_inliers:
            best_inliers = inliers.sum()
            best_plane = (normal, sample[0])
    
    return best_plane
```

#### Object Segmentation

```python
def segment_objects(depth):
    # Compute depth gradients
    grad = np.gradient(depth)
    edges = np.sqrt(grad[0]**2 + grad[1]**2) > threshold
    
    # Connected components
    labels = label(~edges)
    
    # Filter by size
    objects = []
    for region in regionprops(labels):
        if region.area > min_size:
            objects.append({
                'bbox': region.bbox,
                'area': region.area,
                'depth_mean': depth[labels == region.label].mean()
            })
    
    return objects
```

## Deployment Architecture

### Docker Architecture

```
┌─────────────────────────────────────┐
│           Container                 │
│  ┌──────────────────────────────┐  │
│  │  Nginx (Port 80)             │  │
│  │  - Frontend static files     │  │
│  │  - API proxy                 │  │
│  └──────────────────────────────┘  │
│  ┌──────────────────────────────┐  │
│  │  Python Server (Port 8000)   │  │
│  │  - FastAPI                   │  │
│  │  - Model inference           │  │
│  └──────────────────────────────┘  │
│  ┌──────────────────────────────┐  │
│  │  GPU (CUDA)                  │  │
│  │  - PyTorch models            │  │
│  └──────────────────────────────┘  │
└─────────────────────────────────────┘
```

### Kubernetes Architecture

```
┌─────────────────────────────────────────┐
│            Ingress                      │
│  - SSL termination                      │
│  - Load balancing                       │
└─────────────┬───────────────────────────┘
              │
┌─────────────┴───────────────────────────┐
│         Frontend Service                │
│  - 3 replicas                           │
│  - Nginx static serving                 │
└─────────────────────────────────────────┘
              │
┌─────────────┴───────────────────────────┐
│         Backend Service                 │
│  - 2-4 replicas (GPU nodes)            │
│  - Horizontal Pod Autoscaling           │
│  - GPU resource requests                │
└─────────────────────────────────────────┘
              │
┌─────────────┴───────────────────────────┐
│         Storage                         │
│  - PersistentVolume for models          │
│  - S3/GCS for incident data             │
└─────────────────────────────────────────┘
```

## Scaling Strategy

### Vertical Scaling
- Larger GPU instances (V100 → A100)
- More RAM for batch processing
- NVMe storage for fast I/O

### Horizontal Scaling
- Multiple API replicas
- Load balancing across GPUs
- Distributed inference with Ray/Triton

### Optimization Techniques
- Model quantization (FP16, INT8)
- TensorRT optimization
- Batch processing
- Request queuing
- Response caching

## Security

### Authentication
- JWT tokens for API access
- OAuth2 for SSO integration
- API key management

### Data Protection
- HTTPS/TLS encryption
- At-rest encryption (AES-256)
- PII anonymization

### Compliance
- SOC 2 Type II
- GDPR compliance
- NHTSA AV incident reporting standards

## Monitoring

### Metrics
- Request latency (p50, p95, p99)
- GPU utilization
- Model inference time
- Error rates
- Queue depth

### Logging
- Structured logging (JSON)
- Log aggregation (ELK stack)
- Error tracking (Sentry)

### Alerting
- PagerDuty integration
- Slack notifications
- Email alerts

## Future Enhancements

1. **Multi-frame Temporal Analysis**: Video sequence processing
2. **Counterfactual Simulation**: What-if scenario generation
3. **Automated Report Generation**: PDF compliance reports
4. **Real-time Streaming**: Live camera feed analysis
5. **Edge Deployment**: On-vehicle inference
