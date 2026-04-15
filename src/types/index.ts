/**
 * Type definitions for Depth-Anything-Novus
 */

export interface DepthPrediction {
  depth_map_base64: string;
  depth_stats: DepthStats;
  failure_mode: FailureModeClassification;
  inference_time: number;
  visualization_base64?: string;
}

export interface DepthStats {
  min: number;
  max: number;
  mean: number;
  median: number;
  std: number;
  scale: number;
  shift: number;
}

export interface FailureModeClassification {
  sensor_occlusion: number;
  depth_ambiguity: number;
  dynamic_object: number;
  static_obstacle: number;
  emergency_braking: number;
  lane_departure: number;
  predicted: string;
}

export interface CameraParams {
  focal_length?: number;
  fx?: number;
  fy?: number;
  cx?: number;
  cy?: number;
  width?: number;
  height?: number;
}

export interface SceneReconstruction {
  point_cloud: number[][];
  mesh?: {
    vertices: number[][];
    faces: number[][];
    normals: number[][];
  };
  statistics: SceneStatistics;
}

export interface SceneStatistics {
  depth_stats: DepthStats;
  ground_plane?: {
    detected: boolean;
    normal: number[];
    point: number[];
    inlier_ratio: number;
  };
  obstacles: Obstacle[];
  depth_histogram: {
    counts: number[];
    bins: number[];
  };
}

export interface Obstacle {
  id: number;
  bbox: [number, number, number, number];
  depth_mean: number;
  height_estimate: number;
  size: number;
}

export interface Incident {
  id: string;
  timestamp: string;
  name: string;
  description: string;
  image_url: string;
  depth_map_url?: string;
  reconstruction?: SceneReconstruction;
  failure_mode?: FailureModeClassification;
  status: 'pending' | 'analyzing' | 'complete' | 'failed';
  created_at: string;
  updated_at: string;
}

export interface TrainingMetrics {
  epoch: number;
  train_loss: number;
  val_loss: number;
  train_depth_loss: number;
  train_class_loss: number;
  val_abs_rel: number;
  val_rmse: number;
  val_a1: number;
  val_a2: number;
  val_a3: number;
  timestamp: string;
}

export interface HealthStatus {
  status: 'healthy' | 'degraded' | 'unhealthy';
  models: {
    depth_model: boolean;
    classifier: boolean;
    scene_reconstructor: boolean;
  };
  device: string;
  cuda_available: boolean;
  gpu_memory: number;
}

export interface FailureMode {
  id: number;
  name: string;
  description: string;
}

export interface WebSocketMessage {
  type: 'image' | 'depth' | 'ping' | 'pong' | 'error';
  data?: string;
  stats?: DepthStats;
  inference_time?: number;
  error?: string;
}
