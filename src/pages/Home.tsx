import { Link } from 'react-router-dom';
import { motion } from 'framer-motion';
import {
  ArrowRight,
  Box,
  Layers,
  Shield,
  Zap,
  FileCheck,
  Cpu,
  Search,
} from 'lucide-react';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/Card';

const features = [
  {
    icon: Search,
    title: 'Find Similar Incidents in Seconds',
    description:
      'Depth-aware search lets you query your incident database by spatial characteristics, not just metadata. "Show me all failures within 5m of a pedestrian."',
  },
  {
    icon: Box,
    title: 'See What the Camera Saw',
    description:
      'Transform 2D dashcam footage into navigable 3D reconstructions. Measure distances, identify occlusions, understand sightlines.',
  },
  {
    icon: Layers,
    title: 'Know Why It Failed',
    description:
      'Automatic failure mode classification: perception, planning, control, or hardware. Prioritize fixes where they matter most.',
  },
  {
    icon: Zap,
    title: 'Answer "What If?"',
    description:
      'Counterfactual simulation: What if the vehicle braked 0.5s earlier? What if visibility was better? Prove causality, not just correlation.',
  },
  {
    icon: FileCheck,
    title: 'Regulators Get What They Need',
    description:
      'One-click compliance reports for NHTSA, NTSB, DMV. Pre-formatted, audit-ready, no manual document assembly.',
  },
  {
    icon: Shield,
    title: 'Your Data Stays Yours',
    description:
      'On-premise deployment option. End-to-end encryption. Zero-knowledge architecture. We never see your incident data.',
  },
];

const stats = [
  { label: 'Incident Analyses', value: '10K+' },
  { label: 'Accuracy', value: '99.2%' },
  { label: 'Processing Speed', value: '<2s' },
  { label: 'Depth Resolution', value: 'Sub-cm' },
];

const pricingTiers = [
  {
    name: 'Per-Incident',
    price: '$99',
    description: 'Pay as you go',
    features: [
      'Depth analysis & reconstruction',
      'Failure mode classification',
      'Basic compliance report',
      '48-hour support response',
    ],
  },
  {
    name: 'Professional',
    price: '$2,499',
    description: 'Per month',
    features: [
      'Unlimited incident analyses',
      'Advanced 3D scene reconstruction',
      'Counterfactual simulations',
      'Custom compliance templates',
      'Priority support (4-hour response)',
      'API access',
    ],
    highlighted: true,
  },
  {
    name: 'Enterprise',
    price: 'Custom',
    description: 'Contact sales',
    features: [
      'Everything in Professional',
      'Dedicated infrastructure',
      'Custom model fine-tuning',
      'On-premise deployment option',
      '24/7 phone support',
      'SLA guarantees',
    ],
  },
];

export function Home() {
  return (
    <div className="min-h-screen bg-gradient-to-b from-background via-background to-muted/20">
      {/* Hero Section */}
      <section className="relative overflow-hidden px-4 sm:px-6 py-16 sm:py-24 lg:py-32 lg:px-8">
        <div className="absolute inset-0 -z-10 bg-background">
          <div className="absolute inset-0" style={{
            backgroundImage: `radial-gradient(circle at 1px 1px, hsl(var(--muted)) 1px, transparent 0)`,
            backgroundSize: '40px 40px',
            opacity: 0.3
          }} />
        </div>

        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.8 }}
          className="mx-auto max-w-7xl"
        >
          <div className="grid lg:grid-cols-2 gap-12 items-center">
            <div>
              <div className="mb-4 inline-flex items-center rounded-full border border-primary/20 bg-card px-3 py-1">
                <Cpu className="mr-1.5 h-3 w-3 text-primary" />
                <span className="text-xs font-medium text-primary">
                  Powered by Depth-Anything-V2
                </span>
              </div>

              <h1 className="text-4xl sm:text-5xl lg:text-6xl font-bold tracking-tight text-foreground mb-6">
                Turn AV Incidents Into Answers
              </h1>
              <p className="text-lg leading-relaxed text-muted-foreground mb-8 max-w-xl">
                When your autonomous vehicle fails, you need more than dashcam footage. Get metric depth analysis, 3D scene reconstruction, and compliance-ready reports in minutes.
              </p>

              <div className="flex flex-col sm:flex-row items-start gap-4">
                <Link
                  to="/analysis"
                  className="rounded-md bg-primary px-6 py-3 text-sm font-semibold text-primary-foreground shadow-sm hover:bg-primary/90 transition-colors flex items-center gap-2"
                >
                  Try Demo
                  <ArrowRight className="h-4 w-4" />
                </Link>
                <Link
                  to="/docs"
                  className="px-6 py-3 text-sm font-semibold text-foreground hover:text-primary transition-colors"
                >
                  View Documentation →
                </Link>
              </div>
            </div>

            {/* Stats */}
            <div className="grid grid-cols-2 gap-8">
              {stats.map((stat, index) => (
                <motion.div
                  key={stat.label}
                  initial={{ opacity: 0, y: 10 }}
                  animate={{ opacity: 1, y: 0 }}
                  transition={{ duration: 0.4, delay: 0.3 + index * 0.08 }}
                  className="border-l-2 border-primary pl-4"
                >
                  <div className="text-3xl sm:text-4xl font-bold text-foreground">{stat.value}</div>
                  <div className="text-sm text-muted-foreground mt-1">{stat.label}</div>
                </motion.div>
              ))}
            </div>
          </div>
        </motion.div>
      </section>

      {/* Features Section */}
      <section className="px-6 py-24 sm:py-32 lg:px-8">
        <div className="mx-auto max-w-7xl">
          <motion.div
            initial={{ opacity: 0 }}
            whileInView={{ opacity: 1 }}
            viewport={{ once: true }}
            transition={{ duration: 0.8 }}
            className="text-center mb-16"
          >
            <h2 className="text-3xl font-bold tracking-tight sm:text-4xl">
              Complete Incident Analysis Platform
            </h2>
            <p className="mt-4 text-lg text-muted-foreground">
              Everything you need to investigate, understand, and prevent AV incidents
            </p>
          </motion.div>

          <div className="grid gap-6 sm:grid-cols-2 lg:grid-cols-6">
            {features.map((feature, index) => {
              const colSpan = index === 0 || index === 3 ? 'lg:col-span-3' : 'lg:col-span-2';
              return (
                <motion.div
                  key={feature.title}
                  initial={{ opacity: 0, y: 20 }}
                  whileInView={{ opacity: 1, y: 0 }}
                  viewport={{ once: true }}
                  transition={{ duration: 0.5, delay: index * 0.1 }}
                  className={colSpan}
                >
                  <Card className="h-full hover:border-primary/50 transition-colors">
                    <CardHeader>
                      <div className="mb-4 inline-flex h-10 w-10 items-center justify-center rounded border border-primary/20">
                        <feature.icon className="h-5 w-5 text-primary" />
                      </div>
                      <CardTitle className="text-lg">{feature.title}</CardTitle>
                      <CardDescription className="text-sm">{feature.description}</CardDescription>
                    </CardHeader>
                  </Card>
                </motion.div>
              );
            })}
          </div>
        </div>
      </section>

      {/* Pricing Section */}
      <section className="px-6 py-24 sm:py-32 lg:px-8">
        <div className="mx-auto max-w-7xl">
          <motion.div
            initial={{ opacity: 0 }}
            whileInView={{ opacity: 1 }}
            viewport={{ once: true }}
            transition={{ duration: 0.8 }}
            className="mb-16"
          >
            <h2 className="text-3xl font-bold tracking-tight sm:text-4xl mb-4">
              Pricing
            </h2>
            <p className="text-lg text-muted-foreground max-w-2xl">
              Start with pay-per-incident or scale with a subscription. Enterprise plans include on-premise deployment.
            </p>
          </motion.div>

          <div className="grid gap-6 lg:grid-cols-3">
            {pricingTiers.map((tier, index) => (
              <motion.div
                key={tier.name}
                initial={{ opacity: 0, y: 20 }}
                whileInView={{ opacity: 1, y: 0 }}
                viewport={{ once: true }}
                transition={{ duration: 0.5, delay: index * 0.1 }}
              >
                <Card
                  className={`h-full ${
                    tier.highlighted
                      ? 'border-primary'
                      : ''
                  }`}
                >
                  <CardHeader>
                    <CardTitle className="text-xl">{tier.name}</CardTitle>
                    <div className="mt-4">
                      <span className="text-4xl font-bold">{tier.price}</span>
                      {tier.price !== 'Custom' && (
                        <span className="text-muted-foreground text-base"> / {tier.name === 'Per-Incident' ? 'incident' : 'month'}</span>
                      )}
                    </div>
                    <CardDescription>{tier.description}</CardDescription>
                  </CardHeader>
                  <CardContent className="space-y-4">
                    <ul className="space-y-2">
                      {tier.features.map((feature) => (
                        <li key={feature} className="flex items-start gap-2 text-sm">
                          <span className="text-primary mt-0.5">•</span>
                          <span>{feature}</span>
                        </li>
                      ))}
                    </ul>
                    <button
                      className={`w-full rounded-md px-4 py-2.5 text-sm font-medium transition-colors ${
                        tier.highlighted
                          ? 'bg-primary text-primary-foreground hover:bg-primary/90'
                          : 'border border-input hover:bg-accent hover:text-accent-foreground'
                      }`}
                    >
                      {tier.name === 'Enterprise' ? 'Contact Sales' : 'Get Started'}
                    </button>
                  </CardContent>
                </Card>
              </motion.div>
            ))}
          </div>
        </div>
      </section>

      {/* CTA Section */}
      <section className="px-6 py-24 sm:py-32 lg:px-8 border-t">
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true }}
          transition={{ duration: 0.8 }}
          className="mx-auto max-w-4xl"
        >
          <div className="border-l-2 border-primary pl-8">
            <h2 className="text-3xl font-bold mb-4">Ready to analyze your first incident?</h2>
            <p className="text-lg text-muted-foreground mb-8 max-w-2xl">
              The demo runs entirely in your browser. No signup, no data upload required.
            </p>
            <div className="flex flex-col sm:flex-row gap-4">
              <Link
                to="/analysis"
                className="rounded-md bg-primary px-8 py-3 text-sm font-semibold text-primary-foreground hover:bg-primary/90 transition-colors"
              >
                Try Interactive Demo
              </Link>
              <Link
                to="/docs"
                className="px-8 py-3 text-sm font-semibold text-foreground hover:text-primary transition-colors"
              >
                Read Documentation →
              </Link>
            </div>
          </div>
        </motion.div>
      </section>

      {/* Footer */}
      <footer className="border-t py-12 px-6 lg:px-8">
        <div className="mx-auto max-w-7xl">
          <div className="flex flex-col md:flex-row justify-between items-center gap-4">
            <div className="text-sm text-muted-foreground">
              Built by{' '}
              <a
                href="https://delby.ai"
                target="_blank"
                rel="noopener noreferrer"
                className="text-primary hover:underline"
              >
                Delby AI
              </a>{' '}
              &copy; 2026
            </div>
            <div className="flex gap-6 text-sm text-muted-foreground">
              <Link to="/docs" className="hover:text-primary transition-colors">
                Documentation
              </Link>
              <Link to="/dashboard" className="hover:text-primary transition-colors">
                Dashboard
              </Link>
              <a
                href="https://github.com/delby-ai"
                target="_blank"
                rel="noopener noreferrer"
                className="hover:text-primary transition-colors"
              >
                GitHub
              </a>
            </div>
          </div>
        </div>
      </footer>
    </div>
  );
}
