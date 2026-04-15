import { Suspense, useState, useRef } from 'react';
import { Canvas } from '@react-three/fiber';
import { OrbitControls, PerspectiveCamera, Grid, Stats } from '@react-three/drei';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/Card';
import { Button } from '@/components/ui/Button';
import { Upload, Download, RotateCcw, ZoomIn } from 'lucide-react';
import * as THREE from 'three';

interface PointCloudProps {
  points: number[][];
}

function PointCloud({ points }: PointCloudProps) {
  const pointsRef = useRef<THREE.Points>(null);

  // Create geometry from points
  const geometry = new THREE.BufferGeometry();
  const positions = new Float32Array(points.length * 3);
  const colors = new Float32Array(points.length * 3);

  points.forEach((point, i) => {
    positions[i * 3] = point[0];
    positions[i * 3 + 1] = point[1];
    positions[i * 3 + 2] = point[2];

    // Color from depth or RGB if available
    if (point.length > 3) {
      colors[i * 3] = point[3] / 255;
      colors[i * 3 + 1] = point[4] / 255;
      colors[i * 3 + 2] = point[5] / 255;
    } else {
      // Color by depth
      const depth = point[2];
      const normalizedDepth = Math.min(Math.max(depth / 50, 0), 1);
      colors[i * 3] = 1 - normalizedDepth;
      colors[i * 3 + 1] = normalizedDepth;
      colors[i * 3 + 2] = 0.5;
    }
  });

  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));

  return (
    <points ref={pointsRef}>
      <bufferGeometry attach="geometry" {...geometry} />
      <pointsMaterial
        attach="material"
        size={0.05}
        vertexColors
        sizeAttenuation
        transparent
        opacity={0.8}
      />
    </points>
  );
}

function Scene({ pointCloud }: { pointCloud: number[][] | null }) {
  return (
    <>
      <PerspectiveCamera makeDefault position={[0, 5, 10]} />
      <OrbitControls enableDamping dampingFactor={0.05} />

      {/* Lighting */}
      <ambientLight intensity={0.5} />
      <directionalLight position={[10, 10, 5]} intensity={1} />
      <directionalLight position={[-10, -10, -5]} intensity={0.5} />

      {/* Grid - always show */}
      <Grid
        args={[50, 50]}
        position={[0, -0.01, 0]}
        cellSize={1}
        cellThickness={0.5}
        cellColor="#6b7280"
        sectionSize={5}
        sectionThickness={1}
        sectionColor="#9ca3af"
        fadeDistance={50}
        fadeStrength={1}
      />

      {/* Point Cloud */}
      {pointCloud && pointCloud.length > 0 ? (
        <PointCloud points={pointCloud} />
      ) : (
        /* Empty state hint - render subtle placeholder geometry */
        <mesh position={[0, 1, 0]}>
          <boxGeometry args={[0.5, 0.5, 0.5]} />
          <meshStandardMaterial color="#6b7280" opacity={0.3} transparent />
        </mesh>
      )}

      {/* Axes Helper */}
      <axesHelper args={[5]} />
    </>
  );
}

export function SceneViewer3D() {
  const [pointCloud, setPointCloud] = useState<number[][] | null>(null);
  const [showStats, setShowStats] = useState(false);
  const canvasRef = useRef<HTMLCanvasElement>(null);

  const handleLoadSample = () => {
    // Generate sample point cloud
    const samplePoints: number[][] = [];
    for (let x = -10; x <= 10; x += 0.5) {
      for (let z = -10; z <= 10; z += 0.5) {
        const y = Math.sin(x * 0.5) * Math.cos(z * 0.5) * 2;
        const r = 128 + Math.sin(x) * 64;
        const g = 128 + Math.cos(z) * 64;
        const b = 200;
        samplePoints.push([x, y, z, r, g, b]);
      }
    }
    setPointCloud(samplePoints);
  };

  const handleLoadFile = () => {
    // In production, this would open a file dialog
    handleLoadSample();
  };

  const handleExportPLY = () => {
    if (!pointCloud) return;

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
    link.download = `scene_${Date.now()}.ply`;
    link.click();

    URL.revokeObjectURL(url);
  };

  const handleReset = () => {
    setPointCloud(null);
  };

  return (
    <div className="flex-1 space-y-4 p-8 pt-6">
      <div className="flex items-center justify-between space-y-2">
        <div>
          <h2 className="text-3xl font-bold tracking-tight">3D Scene Viewer</h2>
          <p className="text-sm text-muted-foreground mt-1">
            Visualize reconstructed 3D scenes from depth maps. Rotate, pan, and zoom to understand spatial relationships during the incident.
          </p>
        </div>
        <div className="flex items-center space-x-2">
          <Button variant="outline" size="sm" onClick={handleLoadFile}>
            <Upload className="mr-2 h-4 w-4" />
            Load Scene
          </Button>
          <Button variant="outline" size="sm" onClick={handleLoadSample}>
            Load Sample
          </Button>
        </div>
      </div>

      <div className="grid gap-4 md:grid-cols-4">
        {/* 3D Viewport */}
        <Card className="col-span-3">
          <CardHeader>
            <div className="flex items-center justify-between">
              <div>
                <CardTitle>3D Viewport</CardTitle>
                <CardDescription>
                  {pointCloud ? `${pointCloud.length} points loaded` : 'No scene loaded'}
                </CardDescription>
              </div>
              <div className="flex items-center space-x-2">
                <Button variant="ghost" size="icon" onClick={() => setShowStats(!showStats)}>
                  <ZoomIn className="h-4 w-4" />
                </Button>
                <Button variant="ghost" size="icon" onClick={handleReset}>
                  <RotateCcw className="h-4 w-4" />
                </Button>
              </div>
            </div>
          </CardHeader>
          <CardContent>
            {/* Mobile warning */}
            <div className="lg:hidden mb-4 rounded-lg border border-primary/20 bg-primary/10 p-4 text-sm">
              <p className="font-medium text-primary mb-1">Best viewed on desktop</p>
              <p className="text-muted-foreground text-xs">
                3D navigation works best with a mouse. On mobile, use two-finger pinch to zoom and drag to rotate.
              </p>
            </div>

            <div className="w-full h-[400px] lg:h-[600px] rounded-lg overflow-hidden bg-background border">
              <Canvas ref={canvasRef} dpr={[1, 2]}>
                <Suspense fallback={null}>
                  <Scene pointCloud={pointCloud} />
                  {showStats && <Stats />}
                </Suspense>
              </Canvas>
            </div>

            <div className="mt-4 flex flex-col sm:flex-row items-start sm:items-center justify-between gap-2 text-sm text-muted-foreground">
              <p className="hidden sm:block">Left click + drag to rotate • Right click + drag to pan • Scroll to zoom</p>
              <p className="sm:hidden">Two-finger pinch to zoom • Drag to rotate</p>
              {pointCloud && (
                <Button variant="outline" size="sm" onClick={handleExportPLY}>
                  <Download className="mr-2 h-4 w-4" />
                  Export PLY
                </Button>
              )}
            </div>
          </CardContent>
        </Card>

        {/* Controls Panel */}
        <Card>
          <CardHeader>
            <CardTitle>Scene Controls</CardTitle>
            <CardDescription>Adjust visualization settings</CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            <div>
              <label className="text-sm font-medium">Point Size</label>
              <input
                type="range"
                min="0.01"
                max="0.5"
                step="0.01"
                defaultValue="0.05"
                className="w-full"
              />
            </div>

            <div>
              <label className="text-sm font-medium">Opacity</label>
              <input
                type="range"
                min="0.1"
                max="1"
                step="0.1"
                defaultValue="0.8"
                className="w-full"
              />
            </div>

            <div className="space-y-2">
              <label className="flex items-center space-x-2">
                <input type="checkbox" defaultChecked />
                <span className="text-sm">Show Grid</span>
              </label>
              <label className="flex items-center space-x-2">
                <input type="checkbox" defaultChecked />
                <span className="text-sm">Show Axes</span>
              </label>
              <label className="flex items-center space-x-2">
                <input type="checkbox" checked={showStats} onChange={() => setShowStats(!showStats)} />
                <span className="text-sm">Show Stats</span>
              </label>
            </div>

            {pointCloud && (
              <div className="border-t pt-4 space-y-2">
                <h4 className="text-sm font-semibold">Scene Info</h4>
                <div className="space-y-1 text-sm">
                  <div className="flex justify-between">
                    <span className="text-muted-foreground">Points:</span>
                    <span className="font-mono">{pointCloud.length.toLocaleString()}</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-muted-foreground">Has Color:</span>
                    <span>{pointCloud[0]?.length > 3 ? 'Yes' : 'No'}</span>
                  </div>
                </div>
              </div>
            )}
          </CardContent>
        </Card>
      </div>
    </div>
  );
}
