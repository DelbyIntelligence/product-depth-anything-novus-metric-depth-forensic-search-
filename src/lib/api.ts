/**
 * API Client for Depth-Anything-Novus Backend
 */

import axios from 'axios';
import type {
  DepthPrediction,
  SceneReconstruction,
  HealthStatus,
  FailureMode,
  CameraParams,
} from '@/types';

const API_BASE_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000';

export const api = axios.create({
  baseURL: API_BASE_URL,
  timeout: 60000,
  headers: {
    'Content-Type': 'application/json',
  },
});

// Health Check
export async function checkHealth(): Promise<HealthStatus> {
  const response = await api.get('/health');
  return response.data;
}

// Depth Prediction
export async function predictDepth(
  imageBase64: string,
  cameraParams?: CameraParams,
  returnVisualization: boolean = true
): Promise<DepthPrediction> {
  const response = await api.post('/api/depth/predict', {
    image_base64: imageBase64,
    camera_params: cameraParams,
    return_visualization: returnVisualization,
  });
  return response.data;
}

// Upload and Predict
export async function uploadAndPredict(file: File): Promise<Blob> {
  const formData = new FormData();
  formData.append('file', file);

  const response = await api.post('/api/depth/upload', formData, {
    headers: {
      'Content-Type': 'multipart/form-data',
    },
    responseType: 'blob',
  });

  return response.data;
}

// Batch Prediction
export async function batchPredict(
  images: string[],
  cameraParams?: CameraParams
): Promise<{
  batch_id: string;
  num_images: number;
  results: Array<{
    index: number;
    depth_stats: any;
    inference_time: number;
  }>;
  total_time: number;
}> {
  const response = await api.post('/api/batch/predict', {
    images,
    camera_params: cameraParams,
  });
  return response.data;
}

// Scene Reconstruction
export async function reconstructScene(
  imageBase64: string,
  cameraParams: CameraParams,
  depthMapBase64?: string
): Promise<SceneReconstruction> {
  const response = await api.post('/api/scene/reconstruct', {
    image_base64: imageBase64,
    depth_map_base64: depthMapBase64,
    camera_params: cameraParams,
  });
  return response.data;
}

// Get Failure Modes
export async function getFailureModes(): Promise<{ failure_modes: FailureMode[] }> {
  const response = await api.get('/api/failure-modes');
  return response.data;
}

// Get Metrics
export async function getMetrics(): Promise<{
  gpu_memory_allocated: number;
  gpu_memory_reserved: number;
  device_name: string;
  device_capability: [number, number];
}> {
  const response = await api.get('/api/metrics');
  return response.data;
}

// WebSocket Connection
export class DepthWebSocket {
  private ws: WebSocket | null = null;
  private reconnectAttempts = 0;
  private maxReconnectAttempts = 5;
  private reconnectDelay = 1000;

  constructor(
    private url: string = 'ws://localhost:8000/ws/stream',
    private onMessage?: (data: any) => void,
    private onError?: (error: Event) => void,
    private onClose?: () => void
  ) {}

  connect(): void {
    try {
      this.ws = new WebSocket(this.url);

      this.ws.onopen = () => {
        console.log('WebSocket connected');
        this.reconnectAttempts = 0;
      };

      this.ws.onmessage = (event) => {
        try {
          const data = JSON.parse(event.data);
          this.onMessage?.(data);
        } catch (error) {
          console.error('Failed to parse WebSocket message:', error);
        }
      };

      this.ws.onerror = (error) => {
        console.error('WebSocket error:', error);
        this.onError?.(error);
      };

      this.ws.onclose = () => {
        console.log('WebSocket closed');
        this.onClose?.();
        this.attemptReconnect();
      };
    } catch (error) {
      console.error('Failed to create WebSocket:', error);
      this.attemptReconnect();
    }
  }

  private attemptReconnect(): void {
    if (this.reconnectAttempts < this.maxReconnectAttempts) {
      this.reconnectAttempts++;
      console.log(`Reconnecting... Attempt ${this.reconnectAttempts}`);

      setTimeout(() => {
        this.connect();
      }, this.reconnectDelay * this.reconnectAttempts);
    }
  }

  sendImage(imageBase64: string): void {
    if (this.ws?.readyState === WebSocket.OPEN) {
      this.ws.send(
        JSON.stringify({
          type: 'image',
          data: imageBase64,
        })
      );
    } else {
      console.error('WebSocket is not connected');
    }
  }

  ping(): void {
    if (this.ws?.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify({ type: 'ping' }));
    }
  }

  close(): void {
    this.reconnectAttempts = this.maxReconnectAttempts; // Prevent reconnect
    this.ws?.close();
  }

  get isConnected(): boolean {
    return this.ws?.readyState === WebSocket.OPEN;
  }
}

// Utility Functions
export function imageToBase64(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => {
      const base64 = (reader.result as string).split(',')[1];
      resolve(base64);
    };
    reader.onerror = reject;
    reader.readAsDataURL(file);
  });
}

export function base64ToImageUrl(base64: string): string {
  return `data:image/png;base64,${base64}`;
}

export function downloadDepthMap(depthMapBase64: string, filename: string = 'depth_map.png'): void {
  const url = base64ToImageUrl(depthMapBase64);
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  link.click();
}

export function downloadPointCloud(pointCloud: number[][], filename: string = 'point_cloud.ply'): void {
  // Generate PLY file
  const header = `ply
format ascii 1.0
element vertex ${pointCloud.length}
property float x
property float y
property float z
property uchar red
property uchar green
property uchar blue
end_header
`;

  const vertices = pointCloud
    .map((point) => {
      const [x, y, z, r = 255, g = 255, b = 255] = point;
      return `${x} ${y} ${z} ${Math.floor(r)} ${Math.floor(g)} ${Math.floor(b)}`;
    })
    .join('\n');

  const ply = header + vertices;
  const blob = new Blob([ply], { type: 'text/plain' });
  const url = URL.createObjectURL(blob);

  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  link.click();

  URL.revokeObjectURL(url);
}
