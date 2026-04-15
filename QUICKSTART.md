# Quick Start Guide

Get Depth-Anything-Novus running in 5 minutes.

## Prerequisites

- Python 3.10+
- Node.js 18+
- GPU with CUDA 11.8+ (optional, but recommended)

## Option 1: Local Development

### 1. Install Dependencies

**Backend:**
```bash
cd python
pip install -r requirements.txt

# For GPU support:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

**Frontend:**
```bash
npm install
```

### 2. Start Services

**Terminal 1 - Backend:**
```bash
cd python
python inference.py
```
Server: http://localhost:8000

**Terminal 2 - Frontend:**
```bash
npm run dev
```
App: http://localhost:3000

### 3. Use the Application

1. Open http://localhost:3000
2. Navigate to "Incident Analysis"
3. Upload an image
4. Click "Analyze Incident"
5. View depth map and failure mode classification

## Option 2: Docker

### 1. Build and Run

```bash
docker-compose up --build
```

### 2. Access

Application: http://localhost
API: http://localhost/api
Docs: http://localhost/api/docs

## Option 3: Training

### Prepare Data

Create data directory:
```bash
mkdir -p data
```

Add your images and depth maps, or use synthetic data.

### Train Model

```bash
python python/train.py \
  --data_dir ./data \
  --output_dir ./output \
  --model_size large \
  --batch_size 4 \
  --num_epochs 50 \
  --use_amp
```

With multi-GPU:
```bash
python python/train.py \
  --data_dir ./data \
  --num_gpus 4 \
  --batch_size 8
```

## API Usage

### Single Image

```python
import requests
import base64

# Read and encode image
with open('incident.jpg', 'rb') as f:
    image_b64 = base64.b64encode(f.read()).decode()

# Predict
response = requests.post('http://localhost:8000/api/depth/predict', json={
    'image_base64': image_b64,
    'return_visualization': True
})

result = response.json()
print(f"Depth range: {result['depth_stats']['min']:.2f} - {result['depth_stats']['max']:.2f}m")
print(f"Failure mode: {result['failure_mode']['predicted']}")
```

### WebSocket Streaming

```javascript
const ws = new WebSocket('ws://localhost:8000/ws/stream');

ws.onopen = () => {
  // Send image
  ws.send(JSON.stringify({
    type: 'image',
    data: imageBase64
  }));
};

ws.onmessage = (event) => {
  const { data, stats, inference_time } = JSON.parse(event.data);
  console.log(`Depth map received in ${inference_time}s`);
};
```

### Batch Processing

```python
images = [image1_b64, image2_b64, image3_b64]

response = requests.post('http://localhost:8000/api/batch/predict', json={
    'images': images
})

results = response.json()
print(f"Processed {results['num_images']} images in {results['total_time']:.2f}s")
```

## Verification

### Check Health

```bash
curl http://localhost:8000/health
```

Expected output:
```json
{
  "status": "healthy",
  "models": {
    "depth_model": true,
    "classifier": true,
    "scene_reconstructor": true
  },
  "device": "cuda:0",
  "cuda_available": true
}
```

### Test Prediction

```bash
curl -X POST http://localhost:8000/api/depth/upload \
  -F "file=@test_image.jpg" \
  -o depth_output.png
```

## Common Issues

### CUDA Out of Memory

Reduce batch size or use smaller model:
```bash
python train.py --model_size small --batch_size 2
```

### Port Already in Use

Change ports in vite.config.ts (frontend) or inference.py (backend):
```python
uvicorn.run(app, host='0.0.0.0', port=8001)
```

### Dependencies Not Found

Reinstall:
```bash
rm -rf node_modules package-lock.json
npm install

pip install --upgrade -r requirements.txt
```

## Next Steps

- **Training**: Prepare your custom dataset
- **Deployment**: Use Docker for production
- **Scaling**: Add more GPU workers
- **Monitoring**: Integrate with Grafana/Prometheus
- **Documentation**: Read docs/ARCHITECTURE.md

## Support

- Documentation: `/docs`
- API Docs: http://localhost:8000/docs
- Issues: GitHub Issues
- Email: support@delby.ai

## License

Proprietary - Delby AI © 2024
