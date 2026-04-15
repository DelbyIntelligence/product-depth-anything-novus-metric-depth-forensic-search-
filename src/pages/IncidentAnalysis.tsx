import { useState, useRef, useCallback } from 'react';
import { Upload, Image as ImageIcon, Loader2, Download, Eye } from 'lucide-react';
import { useMutation } from '@tanstack/react-query';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/Card';
import { Button } from '@/components/ui/Button';
import { predictDepth, imageToBase64, base64ToImageUrl, downloadDepthMap } from '@/lib/api';
import { formatDuration, getFailureModeColor, getFailureModeLabel } from '@/lib/utils';
import type { DepthPrediction, CameraParams } from '@/types';

export function IncidentAnalysis() {
  const [selectedImage, setSelectedImage] = useState<File | null>(null);
  const [imagePreview, setImagePreview] = useState<string | null>(null);
  const [result, setResult] = useState<DepthPrediction | null>(null);
  const [cameraParams, setCameraParams] = useState<CameraParams>({
    focal_length: 721.5,
    cx: 621,
    cy: 187,
  });

  const fileInputRef = useRef<HTMLInputElement>(null);

  const predictMutation = useMutation({
    mutationFn: async (file: File) => {
      const base64 = await imageToBase64(file);
      return predictDepth(base64, cameraParams, true);
    },
    onSuccess: (data) => {
      setResult(data);
    },
  });

  const handleFileSelect = useCallback((event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (file) {
      setSelectedImage(file);
      setResult(null);

      const reader = new FileReader();
      reader.onload = (e) => {
        setImagePreview(e.target?.result as string);
      };
      reader.readAsDataURL(file);
    }
  }, []);

  const handleDrop = useCallback((event: React.DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    const file = event.dataTransfer.files?.[0];
    if (file && file.type.startsWith('image/')) {
      setSelectedImage(file);
      setResult(null);

      const reader = new FileReader();
      reader.onload = (e) => {
        setImagePreview(e.target?.result as string);
      };
      reader.readAsDataURL(file);
    }
  }, []);

  const handleDragOver = useCallback((event: React.DragEvent<HTMLDivElement>) => {
    event.preventDefault();
  }, []);

  const handleAnalyze = () => {
    if (selectedImage) {
      predictMutation.mutate(selectedImage);
    }
  };

  const handleDownload = () => {
    if (result) {
      downloadDepthMap(result.depth_map_base64, `depth_${Date.now()}.png`);
    }
  };

  const failureModes = result?.failure_mode;
  const sortedModes = failureModes
    ? Object.entries(failureModes)
        .filter(([key]) => key !== 'predicted')
        .sort(([, a], [, b]) => (b as number) - (a as number))
    : [];

  return (
    <div className="flex-1 space-y-4 p-8 pt-6">
      <div className="flex items-center justify-between space-y-2">
        <div>
          <h2 className="text-3xl font-bold tracking-tight">Incident Analysis</h2>
          <p className="text-sm text-muted-foreground mt-1">
            Upload incident footage for metric depth analysis and failure mode classification. All data is processed securely and never leaves your infrastructure.
          </p>
        </div>
      </div>

      <div className="grid gap-4 md:grid-cols-2">
        {/* Upload Section */}
        <Card>
          <CardHeader>
            <CardTitle>Upload Image</CardTitle>
            <CardDescription>Drag and drop or click to select an incident image</CardDescription>
          </CardHeader>
          <CardContent>
            <div
              className="border-2 border-dashed rounded-lg p-8 text-center cursor-pointer hover:border-primary transition-colors"
              onDrop={handleDrop}
              onDragOver={handleDragOver}
              onClick={() => fileInputRef.current?.click()}
            >
              <input
                ref={fileInputRef}
                type="file"
                accept="image/*"
                className="hidden"
                onChange={handleFileSelect}
              />

              {imagePreview ? (
                <div className="space-y-4">
                  <img
                    src={imagePreview}
                    alt="Preview"
                    className="max-h-64 mx-auto rounded-lg object-contain"
                  />
                  <p className="text-sm text-muted-foreground">{selectedImage?.name}</p>
                </div>
              ) : (
                <div className="space-y-2">
                  <Upload className="mx-auto h-12 w-12 text-muted-foreground" />
                  <p className="text-sm text-muted-foreground">
                    Drag and drop an image or click to browse
                  </p>
                </div>
              )}
            </div>

            {/* Camera Parameters */}
            <div className="mt-4 space-y-2">
              <h4 className="text-sm font-medium">Camera Parameters (Optional)</h4>
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                <div>
                  <label htmlFor="focal-length" className="text-xs text-muted-foreground block mb-1">Focal Length</label>
                  <input
                    id="focal-length"
                    type="number"
                    value={cameraParams.focal_length}
                    onChange={(e) =>
                      setCameraParams({ ...cameraParams, focal_length: parseFloat(e.target.value) })
                    }
                    className="w-full rounded-md border border-input bg-background px-3 py-3 text-sm min-h-[44px]"
                    aria-label="Camera focal length parameter"
                  />
                </div>
                <div>
                  <label htmlFor="cx" className="text-xs text-muted-foreground block mb-1">cx</label>
                  <input
                    id="cx"
                    type="number"
                    value={cameraParams.cx}
                    onChange={(e) =>
                      setCameraParams({ ...cameraParams, cx: parseFloat(e.target.value) })
                    }
                    className="w-full rounded-md border border-input bg-background px-3 py-3 text-sm min-h-[44px]"
                    aria-label="Camera center x coordinate"
                  />
                </div>
                <div>
                  <label htmlFor="cy" className="text-xs text-muted-foreground block mb-1">cy</label>
                  <input
                    id="cy"
                    type="number"
                    value={cameraParams.cy}
                    onChange={(e) =>
                      setCameraParams({ ...cameraParams, cy: parseFloat(e.target.value) })
                    }
                    className="w-full rounded-md border border-input bg-background px-3 py-3 text-sm min-h-[44px]"
                    aria-label="Camera center y coordinate"
                  />
                </div>
              </div>
            </div>

            <Button
              onClick={handleAnalyze}
              disabled={!selectedImage || predictMutation.isPending}
              className="w-full mt-4"
            >
              {predictMutation.isPending ? (
                <>
                  <Loader2 className="mr-2 h-4 w-4 animate-spin" />
                  Analyzing...
                </>
              ) : (
                <>
                  <Eye className="mr-2 h-4 w-4" />
                  Analyze Incident
                </>
              )}
            </Button>
          </CardContent>
        </Card>

        {/* Results Section */}
        <Card>
          <CardHeader>
            <CardTitle>Analysis Results</CardTitle>
            <CardDescription>Depth estimation and failure mode classification</CardDescription>
          </CardHeader>
          <CardContent>
            {result ? (
              <div className="space-y-4">
                {/* Depth Visualization */}
                <div>
                  <h4 className="text-sm font-medium mb-2">Depth Map</h4>
                  <div className="relative rounded-lg overflow-hidden">
                    <img
                      src={base64ToImageUrl(result.visualization_base64 || result.depth_map_base64)}
                      alt="Depth Map"
                      className="w-full"
                    />
                  </div>
                  <Button variant="outline" size="sm" onClick={handleDownload} className="mt-2">
                    <Download className="mr-2 h-4 w-4" />
                    Download Depth Map
                  </Button>
                </div>

                {/* Statistics */}
                <div>
                  <h4 className="text-sm font-medium mb-2">Depth Statistics</h4>
                  <div className="grid grid-cols-2 gap-2 text-sm">
                    <div>
                      <span className="text-muted-foreground">Min:</span>{' '}
                      <span className="font-mono">{result.depth_stats.min.toFixed(2)}m</span>
                    </div>
                    <div>
                      <span className="text-muted-foreground">Max:</span>{' '}
                      <span className="font-mono">{result.depth_stats.max.toFixed(2)}m</span>
                    </div>
                    <div>
                      <span className="text-muted-foreground">Mean:</span>{' '}
                      <span className="font-mono">{result.depth_stats.mean.toFixed(2)}m</span>
                    </div>
                    <div>
                      <span className="text-muted-foreground">Std:</span>{' '}
                      <span className="font-mono">{result.depth_stats.std.toFixed(2)}m</span>
                    </div>
                  </div>
                </div>

                {/* Inference Time */}
                <div>
                  <span className="text-sm text-muted-foreground">Processing Time:</span>{' '}
                  <span className="text-sm font-mono">{formatDuration(result.inference_time * 1000)}</span>
                </div>

                {/* Failure Modes */}
                <div>
                  <h4 className="text-sm font-medium mb-2">Failure Mode Classification</h4>
                  <div className="space-y-2">
                    {sortedModes.map(([mode, prob]) => (
                      <div key={mode} className="space-y-1">
                        <div className="flex items-center justify-between text-sm">
                          <span style={{ color: getFailureModeColor(mode) }}>
                            {getFailureModeLabel(mode)}
                          </span>
                          <span className="font-mono">{((prob as number) * 100).toFixed(1)}%</span>
                        </div>
                        <div className="h-2 bg-muted rounded-full overflow-hidden">
                          <div
                            className="h-full rounded-full transition-all"
                            style={{
                              width: `${(prob as number) * 100}%`,
                              backgroundColor: getFailureModeColor(mode),
                            }}
                          />
                        </div>
                      </div>
                    ))}
                  </div>
                </div>

                {/* Predicted Failure Mode */}
                <div className="rounded-lg border p-4 bg-muted/50">
                  <h4 className="text-sm font-medium mb-1">Primary Failure Mode</h4>
                  <p
                    className="text-lg font-semibold"
                    style={{ color: getFailureModeColor(failureModes?.predicted || '') }}
                  >
                    {getFailureModeLabel(failureModes?.predicted || '')}
                  </p>
                </div>
              </div>
            ) : (
              <div className="text-center py-12">
                <div className="inline-flex items-center justify-center w-16 h-16 rounded-full bg-muted mb-4">
                  <ImageIcon className="h-8 w-8 text-muted-foreground" />
                </div>
                <h4 className="text-sm font-medium mb-2">No Analysis Yet</h4>
                <p className="text-sm text-muted-foreground mb-4 max-w-xs mx-auto">
                  Upload an incident image to start depth estimation and failure mode classification
                </p>
                <button
                  onClick={() => fileInputRef.current?.click()}
                  className="text-sm text-primary hover:underline font-medium"
                >
                  Choose a file to begin
                </button>
              </div>
            )}

            {predictMutation.isError && (
              <div className="rounded-lg border border-destructive bg-destructive/10 p-4">
                <h4 className="text-sm font-semibold text-destructive mb-1">Analysis Failed</h4>
                <p className="text-sm text-destructive/90 mb-3">
                  {(predictMutation.error as Error).message}
                </p>
                <button
                  onClick={() => predictMutation.reset()}
                  className="text-sm text-destructive hover:underline font-medium"
                >
                  Try again
                </button>
              </div>
            )}
          </CardContent>
        </Card>
      </div>
    </div>
  );
}
