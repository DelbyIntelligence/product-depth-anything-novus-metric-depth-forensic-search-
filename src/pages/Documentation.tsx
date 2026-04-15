import { useState } from 'react';
import { motion } from 'framer-motion';
import {
  Book,
  Code,
  Rocket,
  Terminal,
  Database,
  Layers,
  GitBranch,
  Zap,
  Shield,
  Menu,
  X,
} from 'lucide-react';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/Card';

const sections = [
  { id: 'getting-started', label: 'Getting Started', icon: Rocket },
  { id: 'api', label: 'API Reference', icon: Code },
  { id: 'architecture', label: 'Architecture', icon: Layers },
  { id: 'deployment', label: 'Deployment', icon: GitBranch },
];

export function Documentation() {
  const [activeSection, setActiveSection] = useState('getting-started');
  const [sidebarOpen, setSidebarOpen] = useState(false);

  return (
    <div className="flex min-h-screen bg-background">
      {/* Mobile overlay */}
      {sidebarOpen && (
        <div
          className="fixed inset-0 bg-background/80 backdrop-blur-sm z-40 lg:hidden"
          onClick={() => setSidebarOpen(false)}
        />
      )}

      {/* Sidebar Navigation */}
      <aside className={`${sidebarOpen ? 'translate-x-0' : '-translate-x-full'} lg:translate-x-0 fixed lg:sticky top-0 h-screen w-64 border-r bg-card backdrop-blur-sm overflow-y-auto z-50 transition-transform duration-200`}>
        <div className="p-6">
          <div className="flex items-center justify-between mb-2">
            <div className="flex items-center gap-2">
              <Book className="h-5 w-5 text-primary" />
              <h2 className="text-lg font-bold">Documentation</h2>
            </div>
            <button
              onClick={() => setSidebarOpen(false)}
              className="lg:hidden"
              aria-label="Close documentation navigation"
            >
              <X className="h-5 w-5" />
            </button>
          </div>
          <p className="text-xs text-muted-foreground mb-6">Technical reference and guides</p>
          <nav className="space-y-1">
            {sections.map((section) => (
              <button
                key={section.id}
                onClick={() => {
                  setActiveSection(section.id);
                  setSidebarOpen(false);
                }}
                className={`w-full flex items-center gap-3 px-3 py-2 rounded-lg text-sm font-medium transition-colors ${
                  activeSection === section.id
                    ? 'bg-primary text-primary-foreground'
                    : 'text-foreground hover:bg-accent hover:text-accent-foreground'
                }`}
              >
                <section.icon className="h-4 w-4" />
                {section.label}
              </button>
            ))}
          </nav>
        </div>
      </aside>

      {/* Main Content */}
      <main className="flex-1 overflow-y-auto">
        {/* Mobile menu button */}
        <div className="sticky top-0 z-30 lg:hidden flex items-center gap-4 h-16 px-6 bg-card/80 backdrop-blur-sm border-b">
          <button
            onClick={() => setSidebarOpen(true)}
            aria-label="Open documentation navigation"
          >
            <Menu className="h-6 w-6" />
          </button>
          <span className="text-sm font-medium">{sections.find(s => s.id === activeSection)?.label}</span>
        </div>
        <div className="max-w-4xl mx-auto p-8 space-y-12">
          {/* Getting Started */}
          {activeSection === 'getting-started' && (
            <motion.div
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.5 }}
            >
              <div className="mb-8">
                <h1 className="text-4xl font-bold mb-4">Getting Started</h1>
                <p className="text-lg text-muted-foreground">
                  Quick start guide to using Depth-Anything-Novus for AV incident analysis
                </p>
              </div>

              <Card className="mb-8">
                <CardHeader>
                  <CardTitle className="flex items-center gap-2">
                    <Rocket className="h-5 w-5" />
                    Quick Start
                  </CardTitle>
                  <CardDescription>Get up and running in minutes</CardDescription>
                </CardHeader>
                <CardContent className="space-y-4">
                  <div>
                    <h3 className="font-semibold mb-2">1. Installation</h3>
                    <div className="bg-muted/50 rounded-lg p-4 font-mono text-sm">
                      <div className="text-muted-foreground"># Clone the repository</div>
                      <div>git clone https://github.com/delby-ai/depth-anything-novus.git</div>
                      <div className="mt-2 text-muted-foreground"># Install dependencies</div>
                      <div>cd depth-anything-novus</div>
                      <div>pip install -r requirements.txt</div>
                      <div>npm install</div>
                    </div>
                  </div>

                  <div>
                    <h3 className="font-semibold mb-2">2. Start the Backend</h3>
                    <div className="bg-muted/50 rounded-lg p-4 font-mono text-sm">
                      <div className="text-muted-foreground"># Start Python inference server</div>
                      <div>python python/api.py</div>
                      <div className="mt-2 text-muted-foreground">
                        # Server runs on http://localhost:8000
                      </div>
                    </div>
                  </div>

                  <div>
                    <h3 className="font-semibold mb-2">3. Start the Frontend</h3>
                    <div className="bg-muted/50 rounded-lg p-4 font-mono text-sm">
                      <div className="text-muted-foreground"># Start React dev server</div>
                      <div>npm run dev</div>
                      <div className="mt-2 text-muted-foreground">
                        # App runs on http://localhost:3000
                      </div>
                    </div>
                  </div>

                  <div>
                    <h3 className="font-semibold mb-2">4. Access the Application</h3>
                    <p className="text-sm text-muted-foreground">
                      Open your browser and navigate to{' '}
                      <code className="bg-muted px-2 py-1 rounded">http://localhost:3000</code>
                    </p>
                  </div>
                </CardContent>
              </Card>

              <Card>
                <CardHeader>
                  <CardTitle className="flex items-center gap-2">
                    <Terminal className="h-5 w-5" />
                    Requirements
                  </CardTitle>
                </CardHeader>
                <CardContent>
                  <ul className="space-y-2 text-sm">
                    <li className="flex items-start gap-2">
                      <span className="text-primary">•</span>
                      <span>Python 3.9+ with PyTorch 2.0+</span>
                    </li>
                    <li className="flex items-start gap-2">
                      <span className="text-primary">•</span>
                      <span>CUDA-capable GPU (recommended: RTX 3090 or better)</span>
                    </li>
                    <li className="flex items-start gap-2">
                      <span className="text-primary">•</span>
                      <span>Node.js 18+ and npm</span>
                    </li>
                    <li className="flex items-start gap-2">
                      <span className="text-primary">•</span>
                      <span>16GB+ RAM (32GB recommended)</span>
                    </li>
                  </ul>
                </CardContent>
              </Card>
            </motion.div>
          )}

          {/* API Reference */}
          {activeSection === 'api' && (
            <motion.div
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.5 }}
            >
              <div className="mb-8">
                <h1 className="text-4xl font-bold mb-4">API Reference</h1>
                <p className="text-lg text-muted-foreground">
                  Complete API documentation for the inference server
                </p>
              </div>

              <Card className="mb-8">
                <CardHeader>
                  <CardTitle className="flex items-center gap-2">
                    <Code className="h-5 w-5" />
                    Base URL
                  </CardTitle>
                </CardHeader>
                <CardContent>
                  <div className="bg-muted/50 rounded-lg p-4 font-mono text-sm">
                    http://localhost:8000/api
                  </div>
                </CardContent>
              </Card>

              <div className="space-y-6">
                <Card>
                  <CardHeader>
                    <CardTitle className="font-mono text-lg">POST /depth/estimate</CardTitle>
                    <CardDescription>Estimate depth from a single image</CardDescription>
                  </CardHeader>
                  <CardContent className="space-y-4">
                    <div>
                      <h4 className="font-semibold mb-2">Request Body</h4>
                      <div className="bg-muted/50 rounded-lg p-4 font-mono text-sm">
                        <pre className="text-xs">
                          {`{
  "image": "base64_encoded_image",
  "return_visualization": true
}`}
                        </pre>
                      </div>
                    </div>
                    <div>
                      <h4 className="font-semibold mb-2">Response</h4>
                      <div className="bg-muted/50 rounded-lg p-4 font-mono text-sm">
                        <pre className="text-xs">
                          {`{
  "depth_map": "base64_encoded_depth",
  "visualization": "base64_encoded_viz",
  "metrics": {
    "min_depth": 0.5,
    "max_depth": 100.0,
    "mean_depth": 15.3
  }
}`}
                        </pre>
                      </div>
                    </div>
                  </CardContent>
                </Card>

                <Card>
                  <CardHeader>
                    <CardTitle className="font-mono text-lg">POST /scene/reconstruct</CardTitle>
                    <CardDescription>Reconstruct 3D scene from depth map</CardDescription>
                  </CardHeader>
                  <CardContent className="space-y-4">
                    <div>
                      <h4 className="font-semibold mb-2">Request Body</h4>
                      <div className="bg-muted/50 rounded-lg p-4 font-mono text-sm">
                        <pre className="text-xs">
                          {`{
  "image": "base64_encoded_image",
  "depth_map": "base64_encoded_depth",
  "camera_params": {
    "fx": 1000.0,
    "fy": 1000.0,
    "cx": 640.0,
    "cy": 360.0
  }
}`}
                        </pre>
                      </div>
                    </div>
                  </CardContent>
                </Card>

                <Card>
                  <CardHeader>
                    <CardTitle className="font-mono text-lg">POST /incident/classify</CardTitle>
                    <CardDescription>Classify incident failure mode</CardDescription>
                  </CardHeader>
                  <CardContent className="space-y-4">
                    <div>
                      <h4 className="font-semibold mb-2">Response</h4>
                      <div className="bg-muted/50 rounded-lg p-4 font-mono text-sm">
                        <pre className="text-xs">
                          {`{
  "failure_mode": "perception",
  "confidence": 0.94,
  "contributing_factors": [
    "low_visibility",
    "object_occlusion"
  ]
}`}
                        </pre>
                      </div>
                    </div>
                  </CardContent>
                </Card>

                <Card>
                  <CardHeader>
                    <CardTitle className="font-mono text-lg">GET /health</CardTitle>
                    <CardDescription>Check system health status</CardDescription>
                  </CardHeader>
                  <CardContent>
                    <div className="bg-muted/50 rounded-lg p-4 font-mono text-sm">
                      <pre className="text-xs">
                        {`{
  "status": "healthy",
  "cuda_available": true,
  "device": "NVIDIA RTX 3090",
  "models": {
    "depth_model": true,
    "classifier": true,
    "scene_reconstructor": true
  }
}`}
                      </pre>
                    </div>
                  </CardContent>
                </Card>
              </div>
            </motion.div>
          )}

          {/* Architecture */}
          {activeSection === 'architecture' && (
            <motion.div
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.5 }}
            >
              <div className="mb-8">
                <h1 className="text-4xl font-bold mb-4">Architecture</h1>
                <p className="text-lg text-muted-foreground">
                  System design and component overview
                </p>
              </div>

              <Card className="mb-8">
                <CardHeader>
                  <CardTitle className="flex items-center gap-2">
                    <Layers className="h-5 w-5" />
                    System Overview
                  </CardTitle>
                </CardHeader>
                <CardContent className="space-y-4">
                  <p className="text-sm text-muted-foreground">
                    Depth-Anything-Novus is built as a modern microservices architecture with
                    separate frontend and backend services.
                  </p>
                  <div className="grid gap-4 sm:grid-cols-2">
                    <div className="border rounded-lg p-4">
                      <h4 className="font-semibold mb-2 flex items-center gap-2">
                        <Database className="h-4 w-4 text-primary" />
                        Backend
                      </h4>
                      <ul className="text-sm text-muted-foreground space-y-1">
                        <li>• Python FastAPI server</li>
                        <li>• PyTorch ML models</li>
                        <li>• CUDA GPU acceleration</li>
                        <li>• RESTful API endpoints</li>
                      </ul>
                    </div>
                    <div className="border rounded-lg p-4">
                      <h4 className="font-semibold mb-2 flex items-center gap-2">
                        <Zap className="h-4 w-4 text-primary" />
                        Frontend
                      </h4>
                      <ul className="text-sm text-muted-foreground space-y-1">
                        <li>• React + TypeScript</li>
                        <li>• Three.js for 3D rendering</li>
                        <li>• Tailwind CSS styling</li>
                        <li>• Real-time visualizations</li>
                      </ul>
                    </div>
                  </div>
                </CardContent>
              </Card>

              <Card className="mb-8">
                <CardHeader>
                  <CardTitle>ML Models</CardTitle>
                </CardHeader>
                <CardContent className="space-y-4">
                  <div>
                    <h4 className="font-semibold mb-2">Depth-Anything-V2</h4>
                    <p className="text-sm text-muted-foreground">
                      State-of-the-art monocular depth estimation model providing metric depth
                      predictions with sub-centimeter accuracy.
                    </p>
                  </div>
                  <div>
                    <h4 className="font-semibold mb-2">Failure Mode Classifier</h4>
                    <p className="text-sm text-muted-foreground">
                      Custom-trained neural network for categorizing AV incident failure modes
                      (perception, planning, control, hardware).
                    </p>
                  </div>
                  <div>
                    <h4 className="font-semibold mb-2">Scene Reconstructor</h4>
                    <p className="text-sm text-muted-foreground">
                      3D reconstruction pipeline converting depth maps and RGB images into textured
                      point clouds and mesh representations.
                    </p>
                  </div>
                </CardContent>
              </Card>

              <Card>
                <CardHeader>
                  <CardTitle className="flex items-center gap-2">
                    <Shield className="h-5 w-5" />
                    Security
                  </CardTitle>
                </CardHeader>
                <CardContent>
                  <ul className="space-y-2 text-sm">
                    <li className="flex items-start gap-2">
                      <span className="text-primary">•</span>
                      <span>End-to-end encryption for data transmission</span>
                    </li>
                    <li className="flex items-start gap-2">
                      <span className="text-primary">•</span>
                      <span>Role-based access control (RBAC)</span>
                    </li>
                    <li className="flex items-start gap-2">
                      <span className="text-primary">•</span>
                      <span>Audit logging for compliance</span>
                    </li>
                    <li className="flex items-start gap-2">
                      <span className="text-primary">•</span>
                      <span>SOC 2 Type II certified infrastructure</span>
                    </li>
                  </ul>
                </CardContent>
              </Card>
            </motion.div>
          )}

          {/* Deployment */}
          {activeSection === 'deployment' && (
            <motion.div
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.5 }}
            >
              <div className="mb-8">
                <h1 className="text-4xl font-bold mb-4">Deployment</h1>
                <p className="text-lg text-muted-foreground">
                  Production deployment guides and best practices
                </p>
              </div>

              <Card className="mb-8">
                <CardHeader>
                  <CardTitle className="flex items-center gap-2">
                    <GitBranch className="h-5 w-5" />
                    Docker Deployment
                  </CardTitle>
                  <CardDescription>Containerized deployment for easy scaling</CardDescription>
                </CardHeader>
                <CardContent className="space-y-4">
                  <div>
                    <h4 className="font-semibold mb-2">Build Images</h4>
                    <div className="bg-muted/50 rounded-lg p-4 font-mono text-sm">
                      <div>docker-compose build</div>
                    </div>
                  </div>
                  <div>
                    <h4 className="font-semibold mb-2">Start Services</h4>
                    <div className="bg-muted/50 rounded-lg p-4 font-mono text-sm">
                      <div>docker-compose up -d</div>
                    </div>
                  </div>
                  <div>
                    <h4 className="font-semibold mb-2">Scale Services</h4>
                    <div className="bg-muted/50 rounded-lg p-4 font-mono text-sm">
                      <div>docker-compose up -d --scale api=3</div>
                    </div>
                  </div>
                </CardContent>
              </Card>

              <Card className="mb-8">
                <CardHeader>
                  <CardTitle>Environment Variables</CardTitle>
                </CardHeader>
                <CardContent>
                  <div className="bg-muted/50 rounded-lg p-4 font-mono text-sm">
                    <pre className="text-xs">
                      {`# Backend
CUDA_VISIBLE_DEVICES=0
MODEL_CACHE_DIR=/models
MAX_WORKERS=4

# Frontend
VITE_API_URL=http://localhost:8000
VITE_WS_URL=ws://localhost:8000`}
                    </pre>
                  </div>
                </CardContent>
              </Card>

              <Card>
                <CardHeader>
                  <CardTitle>Production Checklist</CardTitle>
                </CardHeader>
                <CardContent>
                  <ul className="space-y-2 text-sm">
                    <li className="flex items-start gap-2">
                      <input type="checkbox" className="mt-1" />
                      <span>Configure HTTPS with valid SSL certificates</span>
                    </li>
                    <li className="flex items-start gap-2">
                      <input type="checkbox" className="mt-1" />
                      <span>Set up load balancing for high availability</span>
                    </li>
                    <li className="flex items-start gap-2">
                      <input type="checkbox" className="mt-1" />
                      <span>Enable monitoring and alerting</span>
                    </li>
                    <li className="flex items-start gap-2">
                      <input type="checkbox" className="mt-1" />
                      <span>Configure backup and disaster recovery</span>
                    </li>
                    <li className="flex items-start gap-2">
                      <input type="checkbox" className="mt-1" />
                      <span>Set up CI/CD pipeline</span>
                    </li>
                    <li className="flex items-start gap-2">
                      <input type="checkbox" className="mt-1" />
                      <span>Review security hardening checklist</span>
                    </li>
                  </ul>
                </CardContent>
              </Card>
            </motion.div>
          )}
        </div>
      </main>
    </div>
  );
}
