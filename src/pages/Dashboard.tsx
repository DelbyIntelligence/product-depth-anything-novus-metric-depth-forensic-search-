import { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { Link } from 'react-router-dom';
import { Activity, TrendingUp, AlertTriangle, Layers } from 'lucide-react';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/Card';
import { ErrorMessage } from '@/components/ui/ErrorMessage';
import { checkHealth, getMetrics } from '@/lib/api';
import { formatBytes } from '@/lib/utils';
import type { HealthStatus } from '@/types';
import {
  LineChart,
  Line,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
  Area,
  AreaChart,
} from 'recharts';

// Mock training data
const trainingData = [
  { epoch: 0, train_loss: 0.85, val_loss: 0.88, accuracy: 0.72 },
  { epoch: 1, train_loss: 0.72, val_loss: 0.75, accuracy: 0.78 },
  { epoch: 2, train_loss: 0.65, val_loss: 0.68, accuracy: 0.82 },
  { epoch: 3, train_loss: 0.58, val_loss: 0.62, accuracy: 0.85 },
  { epoch: 4, train_loss: 0.52, val_loss: 0.58, accuracy: 0.87 },
  { epoch: 5, train_loss: 0.48, val_loss: 0.55, accuracy: 0.89 },
  { epoch: 6, train_loss: 0.45, val_loss: 0.53, accuracy: 0.90 },
  { epoch: 7, train_loss: 0.42, val_loss: 0.52, accuracy: 0.91 },
  { epoch: 8, train_loss: 0.40, val_loss: 0.51, accuracy: 0.92 },
  { epoch: 9, train_loss: 0.38, val_loss: 0.50, accuracy: 0.92 },
];

// Mock performance data
const performanceData = [
  { time: '00:00', latency: 1.8, throughput: 45 },
  { time: '04:00', latency: 1.9, throughput: 43 },
  { time: '08:00', latency: 2.1, throughput: 38 },
  { time: '12:00', latency: 2.4, throughput: 35 },
  { time: '16:00', latency: 2.2, throughput: 40 },
  { time: '20:00', latency: 2.0, throughput: 42 },
];

// Mock failure mode distribution
const failureModeData = [
  { mode: 'Perception', count: 45, color: 'hsl(var(--primary))' },
  { mode: 'Planning', count: 32, color: 'hsl(217.2 91.2% 59.8%)' },
  { mode: 'Control', count: 18, color: 'hsl(142.1 76.2% 36.3%)' },
  { mode: 'Hardware', count: 12, color: 'hsl(0 84.2% 60.2%)' },
];

export function Dashboard() {
  const [recentIncidents] = useState(12);
  const [avgProcessingTime] = useState(2.34);

  const { data: health, isLoading: healthLoading, error: healthError, refetch: refetchHealth } = useQuery<HealthStatus>({
    queryKey: ['health'],
    queryFn: checkHealth,
    refetchInterval: 10000,
  });

  const { data: metrics } = useQuery({
    queryKey: ['metrics'],
    queryFn: getMetrics,
    refetchInterval: 5000,
    enabled: health?.cuda_available,
  });

  const stats = [
    {
      title: 'Recent Incidents',
      value: recentIncidents.toString(),
      description: 'Last 24 hours',
      icon: Activity,
      trend: '+12%',
    },
    {
      title: 'Avg Processing Time',
      value: `${avgProcessingTime.toFixed(2)}s`,
      description: 'Per incident',
      icon: TrendingUp,
      trend: '-8%',
    },
    {
      title: 'Active Alerts',
      value: '3',
      description: 'Requires attention',
      icon: AlertTriangle,
      trend: '0%',
    },
    {
      title: 'Model Status',
      value: health?.status === 'healthy' ? 'Online' : 'Offline',
      description: health?.device || 'Unknown',
      icon: Layers,
      trend: null,
    },
  ];

  if (healthLoading) {
    return (
      <div className="flex-1 space-y-4 p-8 pt-6">
        <div className="flex items-center justify-between">
          <div>
            <div className="h-9 w-64 bg-muted rounded animate-pulse" />
            <div className="h-4 w-48 bg-muted rounded animate-pulse mt-2" />
          </div>
          <div className="h-6 w-32 bg-muted rounded animate-pulse" />
        </div>

        <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-4">
          {[...Array(4)].map((_, i) => (
            <Card key={i}>
              <CardHeader className="pb-2">
                <div className="h-4 w-24 bg-muted rounded animate-pulse" />
              </CardHeader>
              <CardContent>
                <div className="h-8 w-16 bg-muted rounded animate-pulse mb-2" />
                <div className="h-3 w-32 bg-muted rounded animate-pulse" />
              </CardContent>
            </Card>
          ))}
        </div>

        <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-7">
          <Card className="col-span-4">
            <CardHeader>
              <div className="h-6 w-48 bg-muted rounded animate-pulse" />
            </CardHeader>
            <CardContent>
              <div className="h-64 bg-muted rounded animate-pulse" />
            </CardContent>
          </Card>
          <Card className="col-span-3">
            <CardHeader>
              <div className="h-6 w-32 bg-muted rounded animate-pulse" />
            </CardHeader>
            <CardContent className="space-y-2">
              {[...Array(4)].map((_, i) => (
                <div key={i} className="h-10 bg-muted rounded animate-pulse" />
              ))}
            </CardContent>
          </Card>
        </div>
      </div>
    );
  }

  if (healthError) {
    return (
      <div className="flex-1 flex items-center justify-center p-8">
        <ErrorMessage
          title="Failed to Load Dashboard"
          message="Unable to connect to the inference server. Make sure the backend is running."
          onRetry={refetchHealth}
        />
      </div>
    );
  }

  return (
    <div className="flex-1 space-y-4 p-8 pt-6">
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-3xl font-bold tracking-tight">System Dashboard</h2>
          <p className="text-sm text-muted-foreground mt-1">
            Real-time ML infrastructure monitoring · <Link to="/analysis" className="text-primary hover:underline">Start analyzing incidents →</Link>
          </p>
        </div>
        <div className="flex items-center space-x-2">
          <div
            className={`h-2.5 w-2.5 rounded-full ${
              health?.status === 'healthy' ? 'bg-green-500' : 'bg-red-500'
            } animate-pulse`}
          />
          <span className="text-sm font-medium">
            {health?.status === 'healthy' ? 'System Healthy' : 'System Degraded'}
          </span>
        </div>
      </div>

      {/* Stats Grid */}
      <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-4">
        {stats.map((stat, index) => (
          <Card key={stat.title} className={index === 0 ? 'md:col-span-2 lg:col-span-1' : ''}>
            <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
              <CardTitle className="text-sm font-medium text-muted-foreground">{stat.title}</CardTitle>
              <stat.icon className="h-4 w-4 text-muted-foreground" />
            </CardHeader>
            <CardContent>
              <div className="text-3xl font-bold">{stat.value}</div>
              <p className="text-xs text-muted-foreground mt-1">{stat.description}</p>
              {stat.trend && (
                <p
                  className={`text-xs mt-1 font-medium ${
                    stat.trend.startsWith('+') ? 'text-green-600' : 'text-red-600'
                  }`}
                >
                  {stat.trend} from last period
                </p>
              )}
            </CardContent>
          </Card>
        ))}
      </div>

      <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-7">
        {/* System Info */}
        <Card className="col-span-4">
          <CardHeader>
            <CardTitle>System Information</CardTitle>
            <CardDescription>ML infrastructure status and metrics</CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            <div className="space-y-2">
              <div className="flex items-center justify-between">
                <span className="text-sm font-medium">Depth Model</span>
                <span
                  className={`text-sm ${
                    health?.models.depth_model ? 'text-green-500' : 'text-red-500'
                  }`}
                >
                  {health?.models.depth_model ? 'Loaded' : 'Not Loaded'}
                </span>
              </div>
              <div className="flex items-center justify-between">
                <span className="text-sm font-medium">Failure Classifier</span>
                <span
                  className={`text-sm ${
                    health?.models.classifier ? 'text-green-500' : 'text-red-500'
                  }`}
                >
                  {health?.models.classifier ? 'Loaded' : 'Not Loaded'}
                </span>
              </div>
              <div className="flex items-center justify-between">
                <span className="text-sm font-medium">Scene Reconstructor</span>
                <span
                  className={`text-sm ${
                    health?.models.scene_reconstructor ? 'text-green-500' : 'text-red-500'
                  }`}
                >
                  {health?.models.scene_reconstructor ? 'Loaded' : 'Not Loaded'}
                </span>
              </div>
            </div>

            {metrics && (
              <div className="space-y-2 border-t pt-4">
                <h4 className="text-sm font-semibold">GPU Metrics</h4>
                <div className="flex items-center justify-between">
                  <span className="text-sm font-medium">Device</span>
                  <span className="text-sm text-muted-foreground">{metrics.device_name}</span>
                </div>
                <div className="flex items-center justify-between">
                  <span className="text-sm font-medium">Memory Allocated</span>
                  <span className="text-sm text-muted-foreground">
                    {formatBytes(metrics.gpu_memory_allocated * 1e9)}
                  </span>
                </div>
                <div className="flex items-center justify-between">
                  <span className="text-sm font-medium">Memory Reserved</span>
                  <span className="text-sm text-muted-foreground">
                    {formatBytes(metrics.gpu_memory_reserved * 1e9)}
                  </span>
                </div>
                <div className="flex items-center justify-between">
                  <span className="text-sm font-medium">Compute Capability</span>
                  <span className="text-sm text-muted-foreground">
                    {metrics.device_capability.join('.')}
                  </span>
                </div>
              </div>
            )}
          </CardContent>
        </Card>

        {/* Quick Actions */}
        <Card className="col-span-3">
          <CardHeader>
            <CardTitle>Quick Actions</CardTitle>
            <CardDescription>Common tasks and operations</CardDescription>
          </CardHeader>
          <CardContent className="space-y-2">
            <button className="w-full rounded-md bg-primary px-4 py-2 text-sm font-medium text-primary-foreground hover:bg-primary/90">
              Analyze New Incident
            </button>
            <button className="w-full rounded-md border border-input px-4 py-2 text-sm font-medium hover:bg-accent hover:text-accent-foreground">
              View Recent Reports
            </button>
            <button className="w-full rounded-md border border-input px-4 py-2 text-sm font-medium hover:bg-accent hover:text-accent-foreground">
              3D Scene Viewer
            </button>
            <button className="w-full rounded-md border border-input px-4 py-2 text-sm font-medium hover:bg-accent hover:text-accent-foreground">
              Export Compliance Report
            </button>
          </CardContent>
        </Card>
      </div>

      {/* Training Curves */}
      <div className="grid gap-4 md:grid-cols-2">
        <Card>
          <CardHeader>
            <CardTitle>Model Training Progress</CardTitle>
            <CardDescription>Loss curves over training epochs</CardDescription>
          </CardHeader>
          <CardContent>
            <ResponsiveContainer width="100%" height={300}>
              <LineChart data={trainingData}>
                <CartesianGrid strokeDasharray="3 3" className="stroke-muted" />
                <XAxis
                  dataKey="epoch"
                  label={{ value: 'Epoch', position: 'insideBottom', offset: -5 }}
                  className="text-xs"
                />
                <YAxis label={{ value: 'Loss', angle: -90, position: 'insideLeft' }} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: 'hsl(var(--card))',
                    border: '1px solid hsl(var(--border))',
                    borderRadius: '8px',
                  }}
                />
                <Legend />
                <Line
                  type="monotone"
                  dataKey="train_loss"
                  stroke="hsl(var(--primary))"
                  strokeWidth={2}
                  name="Training Loss"
                  dot={false}
                />
                <Line
                  type="monotone"
                  dataKey="val_loss"
                  stroke="hsl(217.2 91.2% 59.8%)"
                  strokeWidth={2}
                  name="Validation Loss"
                  dot={false}
                />
              </LineChart>
            </ResponsiveContainer>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle>Model Accuracy</CardTitle>
            <CardDescription>Classification accuracy over training</CardDescription>
          </CardHeader>
          <CardContent>
            <ResponsiveContainer width="100%" height={300}>
              <AreaChart data={trainingData}>
                <CartesianGrid strokeDasharray="3 3" className="stroke-muted" />
                <XAxis
                  dataKey="epoch"
                  label={{ value: 'Epoch', position: 'insideBottom', offset: -5 }}
                />
                <YAxis domain={[0.7, 1.0]} label={{ value: 'Accuracy', angle: -90, position: 'insideLeft' }} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: 'hsl(var(--card))',
                    border: '1px solid hsl(var(--border))',
                    borderRadius: '8px',
                  }}
                  formatter={(value: number) => `${(value * 100).toFixed(1)}%`}
                />
                <Area
                  type="monotone"
                  dataKey="accuracy"
                  stroke="hsl(142.1 76.2% 36.3%)"
                  fill="hsl(142.1 76.2% 36.3%)"
                  fillOpacity={0.3}
                  strokeWidth={2}
                />
              </AreaChart>
            </ResponsiveContainer>
          </CardContent>
        </Card>
      </div>

      {/* Performance & Failure Modes */}
      <div className="grid gap-4 md:grid-cols-2">
        <Card>
          <CardHeader>
            <CardTitle>System Performance</CardTitle>
            <CardDescription>Latency and throughput over 24 hours</CardDescription>
          </CardHeader>
          <CardContent>
            <ResponsiveContainer width="100%" height={300}>
              <LineChart data={performanceData}>
                <CartesianGrid strokeDasharray="3 3" className="stroke-muted" />
                <XAxis dataKey="time" />
                <YAxis yAxisId="left" label={{ value: 'Latency (s)', angle: -90, position: 'insideLeft' }} />
                <YAxis yAxisId="right" orientation="right" label={{ value: 'Throughput', angle: 90, position: 'insideRight' }} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: 'hsl(var(--card))',
                    border: '1px solid hsl(var(--border))',
                    borderRadius: '8px',
                  }}
                />
                <Legend />
                <Line
                  yAxisId="left"
                  type="monotone"
                  dataKey="latency"
                  stroke="hsl(var(--primary))"
                  strokeWidth={2}
                  name="Latency (s)"
                  dot={false}
                />
                <Line
                  yAxisId="right"
                  type="monotone"
                  dataKey="throughput"
                  stroke="hsl(142.1 76.2% 36.3%)"
                  strokeWidth={2}
                  name="Throughput (req/min)"
                  dot={false}
                />
              </LineChart>
            </ResponsiveContainer>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle>Failure Mode Distribution</CardTitle>
            <CardDescription>Classification breakdown of recent incidents</CardDescription>
          </CardHeader>
          <CardContent>
            <ResponsiveContainer width="100%" height={300}>
              <BarChart data={failureModeData}>
                <CartesianGrid strokeDasharray="3 3" className="stroke-muted" />
                <XAxis dataKey="mode" />
                <YAxis label={{ value: 'Count', angle: -90, position: 'insideLeft' }} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: 'hsl(var(--card))',
                    border: '1px solid hsl(var(--border))',
                    borderRadius: '8px',
                  }}
                />
                <Bar dataKey="count" fill="hsl(var(--primary))" radius={[8, 8, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </CardContent>
        </Card>
      </div>

      {/* Recent Activity */}
      <Card>
        <CardHeader>
          <CardTitle>Recent Activity</CardTitle>
          <CardDescription>Latest incident analyses and system events</CardDescription>
        </CardHeader>
        <CardContent>
          <div className="space-y-4">
            {[...Array(5)].map((_, i) => (
              <div key={i} className="flex items-center">
                <div className="flex-1 space-y-1">
                  <p className="text-sm font-medium leading-none">
                    Incident #{1000 + i} - Depth Analysis Complete
                  </p>
                  <p className="text-sm text-muted-foreground">
                    {new Date(Date.now() - i * 3600000).toLocaleString()}
                  </p>
                </div>
                <span className="rounded-full bg-green-500/10 px-3 py-1 text-xs font-medium text-green-500">
                  Complete
                </span>
              </div>
            ))}
          </div>
        </CardContent>
      </Card>
    </div>
  );
}
