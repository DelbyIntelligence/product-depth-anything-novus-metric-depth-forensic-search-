import { BrowserRouter, Routes, Route, Link, useLocation } from 'react-router-dom';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { LayoutDashboard, Activity, Box, FileText, Menu, X, Home, BookOpen, Moon, Sun } from 'lucide-react';
import { useState, useEffect } from 'react';
import { Dashboard } from './pages/Dashboard';
import { IncidentAnalysis } from './pages/IncidentAnalysis';
import { SceneViewer3D } from './pages/SceneViewer3D';
import { Home as HomePage } from './pages/Home';
import { Documentation } from './pages/Documentation';
import { useThemeStore } from './store/theme';
import { cn } from './lib/utils';
import { Card, CardContent } from './components/ui/Card';

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      refetchOnWindowFocus: false,
      retry: 1,
    },
  },
});

const navigation = [
  { name: 'Home', href: '/', icon: Home },
  { name: 'Dashboard', href: '/dashboard', icon: LayoutDashboard },
  { name: 'Incident Analysis', href: '/analysis', icon: Activity },
  { name: '3D Scene Viewer', href: '/viewer', icon: Box },
  { name: 'Documentation', href: '/docs', icon: BookOpen },
  { name: 'Reports', href: '/reports', icon: FileText },
];

function Sidebar({ isOpen, onClose }: { isOpen: boolean; onClose: () => void }) {
  const location = useLocation();

  return (
    <>
      {/* Mobile overlay */}
      {isOpen && (
        <div
          className="fixed inset-0 bg-background/80 backdrop-blur-sm z-40 lg:hidden"
          onClick={onClose}
        />
      )}

      {/* Sidebar */}
      <aside
        className={cn(
          'fixed inset-y-0 left-0 z-50 w-64 bg-card border-r transform transition-transform duration-200 ease-in-out lg:translate-x-0',
          isOpen ? 'translate-x-0' : '-translate-x-full'
        )}
        aria-label="Main navigation"
      >
        <div className="flex h-16 items-center justify-between border-b px-6">
          <h1 className="text-xl font-bold text-foreground">
            Depth-Anything-Novus
          </h1>
          <button
            onClick={onClose}
            className="lg:hidden"
            aria-label="Close navigation menu"
          >
            <X className="h-6 w-6" />
          </button>
        </div>

        <nav className="space-y-1 p-4" aria-label="Primary navigation">
          {navigation.map((item) => {
            const isActive = location.pathname === item.href;
            return (
              <Link
                key={item.name}
                to={item.href}
                onClick={onClose}
                className={cn(
                  'flex items-center gap-3 rounded-lg px-3 py-2 text-sm font-medium transition-colors',
                  isActive
                    ? 'bg-primary text-primary-foreground'
                    : 'text-muted-foreground hover:bg-accent hover:text-accent-foreground'
                )}
                aria-current={isActive ? 'page' : undefined}
              >
                <item.icon className="h-5 w-5" aria-hidden="true" />
                {item.name}
              </Link>
            );
          })}
        </nav>

        <div className="absolute bottom-0 left-0 right-0 border-t p-4">
          <div className="space-y-1 text-sm">
            <p className="font-medium">Delby AI</p>
            <p className="text-xs text-muted-foreground">v1.0.0</p>
            <p className="text-xs text-muted-foreground">
              Metric Depth Forensic Search for AV Incidents
            </p>
          </div>
        </div>
      </aside>
    </>
  );
}

function AppLayout() {
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const location = useLocation();
  const { theme, toggleTheme } = useThemeStore();

  // Hide sidebar on home and docs pages
  const isFullWidthPage = location.pathname === '/' || location.pathname === '/docs';

  return (
    <div className="min-h-screen bg-background">
      {/* Skip to main content link */}
      <a
        href="#main-content"
        className="sr-only focus:not-sr-only focus:absolute focus:top-4 focus:left-4 focus:z-50 focus:px-4 focus:py-2 focus:bg-primary focus:text-primary-foreground focus:rounded-md"
      >
        Skip to main content
      </a>

      {!isFullWidthPage && <Sidebar isOpen={sidebarOpen} onClose={() => setSidebarOpen(false)} />}

      {/* Main content */}
      <div className={!isFullWidthPage ? 'lg:pl-64' : ''}>
        {/* Top bar */}
        {!isFullWidthPage && (
          <header className="sticky top-0 z-30 flex h-16 items-center gap-4 border-b bg-card/80 backdrop-blur-sm px-6">
            <button onClick={() => setSidebarOpen(true)} className="lg:hidden">
              <Menu className="h-6 w-6" />
            </button>

            <div className="flex-1" />

            <div className="flex items-center gap-4">
              <button
                onClick={toggleTheme}
                className="rounded-lg p-2 hover:bg-accent transition-colors"
                aria-label="Toggle theme"
              >
                {theme === 'dark' ? <Sun className="h-5 w-5" /> : <Moon className="h-5 w-5" />}
              </button>
              <div className="text-sm text-muted-foreground">
                {new Date().toLocaleDateString('en-US', {
                  weekday: 'long',
                  year: 'numeric',
                  month: 'long',
                  day: 'numeric',
                })}
              </div>
            </div>
          </header>
        )}

        {/* Floating theme toggle for full-width pages */}
        {isFullWidthPage && (
          <button
            onClick={toggleTheme}
            className="fixed top-6 right-6 z-50 rounded-full p-3 bg-card border shadow-lg hover:scale-105 transition-transform"
            aria-label="Toggle theme"
          >
            {theme === 'dark' ? <Sun className="h-5 w-5" /> : <Moon className="h-5 w-5" />}
          </button>
        )}

        {/* Page content */}
        <main id="main-content" className="flex-1">
          <Routes>
            <Route path="/" element={<HomePage />} />
            <Route path="/dashboard" element={<Dashboard />} />
            <Route path="/analysis" element={<IncidentAnalysis />} />
            <Route path="/viewer" element={<SceneViewer3D />} />
            <Route path="/docs" element={<Documentation />} />
            <Route
              path="/reports"
              element={
                <div className="flex-1 p-8 pt-6">
                  <h2 className="text-3xl font-bold tracking-tight mb-2">Compliance Reports</h2>
                  <p className="text-sm text-muted-foreground mb-8">
                    Generate audit-ready reports for regulatory bodies
                  </p>
                  <Card className="max-w-2xl">
                    <CardContent className="p-12 text-center">
                      <div className="inline-flex items-center justify-center w-16 h-16 rounded-full bg-muted mb-4">
                        <FileText className="h-8 w-8 text-muted-foreground" />
                      </div>
                      <h3 className="text-lg font-semibold mb-2">Coming Soon</h3>
                      <p className="text-sm text-muted-foreground mb-4 max-w-sm mx-auto">
                        Automated compliance reporting is in development. You'll be able to generate
                        NHTSA, NTSB, and DMV-compliant reports directly from incident analyses.
                      </p>
                      <p className="text-xs text-muted-foreground">
                        Expected: Q3 2026
                      </p>
                    </CardContent>
                  </Card>
                </div>
              }
            />
          </Routes>
        </main>
      </div>
    </div>
  );
}

export function App() {
  const { setTheme, theme } = useThemeStore();

  useEffect(() => {
    // Initialize theme on mount
    setTheme(theme);
  }, []);

  return (
    <QueryClientProvider client={queryClient}>
      <BrowserRouter basename="/delby-agents">
        <AppLayout />
      </BrowserRouter>
    </QueryClientProvider>
  );
}
