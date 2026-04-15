# Design System - Depth-Anything-Novus

**Last updated:** 2026-04-15  
**Status:** Minimal documentation (discovered patterns from implementation)

## Brand Identity

**Product:** Enterprise AV incident analysis platform  
**Audience:** AV safety engineers, incident investigators, compliance teams  
**Tone:** Professional, trustworthy, technical but accessible

## Colors

Uses Tailwind CSS variables for dark/light theme support.

**Primary:**
- `--primary` / `--primary-foreground` - Blue accent, CTAs, active states
- Used for: buttons, links, active navigation, important accents

**Neutral:**
- `--background` - Page background
- `--foreground` - Primary text
- `--muted` / `--muted-foreground` - Secondary text, disabled states
- `--card` / `--card-foreground` - Card backgrounds

**Semantic:**
- `--destructive` / `--destructive-foreground` - Errors, warnings
- `--accent` / `--accent-foreground` - Hover states, subtle highlights

**Brand Color:**
- Primary: `#3b82f6` (blue-500) - defined in `index.html` theme-color meta tag
- This is Tailwind's default blue, acceptable for now
- **TODO:** Consider establishing a unique brand color for differentiation

**Usage:**
- Avoid purple/pink gradients (AI template aesthetic removed in 2026-04-15 audit)
- Use `border-l-2 border-primary` for brand accents (established pattern in hero, CTA, stats)

## Typography

**System:** Tailwind defaults (Inter font family on most systems)  
**TODO:** Define custom type scale if needed

**Hierarchy:**
- Page titles: `text-3xl font-bold tracking-tight`
- Section headings: `text-xl sm:text-2xl font-bold`
- Card titles: `text-lg font-semibold`
- Body: `text-sm` or `text-base`
- Captions: `text-xs text-muted-foreground`

## Spacing

**System:** Tailwind spacing scale (4px base unit)

**Patterns:**
- Page padding: `p-8 pt-6`
- Section spacing: `space-y-4`
- Card content padding: `p-6` (CardHeader/CardContent)
- Gap between grid items: `gap-4` to `gap-8`

## Components

**Card** (`src/components/ui/Card.tsx`):
- Container with border, rounded corners, background
- Used for: feature cards, pricing tiers, content sections
- Pattern: Always use CardHeader + CardContent for internal structure

**Button** (`src/components/ui/Button.tsx`):
- Primary: `bg-primary text-primary-foreground`
- Secondary: `border border-input hover:bg-accent`
- Sizes: default, sm, lg, icon
- No scale transforms on hover (removed for professional feel)

**LoadingSpinner** (`src/components/ui/LoadingSpinner.tsx`):
- Use sparingly - prefer skeleton states for layout-aware loading

**ErrorMessage** (`src/components/ui/ErrorMessage.tsx`):
- Standard error display with retry action

## Icons

**Library:** Lucide React  
**Size:** Typically `h-4 w-4` or `h-5 w-5`  
**Color:** Inherit from parent or `text-muted-foreground`  
**Pattern:** Icons should be functional, not decorative

## Animation

**Library:** Framer Motion

**Standards:**
- Page enter: `opacity: 0 → 1`, `y: 20 → 0`, duration 0.5s
- Stagger child animations: delay by index * 0.1
- Avoid scale transforms (too playful for enterprise)
- Pulse animation for live status indicators only

## Layout Patterns

**Homepage hero:**
- Asymmetric 2-column grid on desktop
- Left column: content, CTAs
- Right column: stats or visual element
- Background: subtle pattern (dot grid), not gradients

**Feature grids:**
- Asymmetric layouts preferred (6-column grid with varied spans)
- Avoid perfect 3-column symmetry

**Navigation:**
- Sidebar on desktop (w-64, fixed)
- Hamburger menu on mobile
- Active state: `bg-primary text-primary-foreground`

## Interaction States

See Pass 2 audit for comprehensive state coverage requirements.

**Pattern:**
- Empty states: icon in circle + heading + description + action
- Error states: heading + message + recovery action
- Loading: skeleton states matching content shape (not center spinners)

## Responsive Breakpoints

Tailwind defaults:
- `sm:` 640px
- `md:` 768px  
- `lg:` 1024px
- `xl:` 1280px

## Accessibility

**WCAG 2.1 Level AA Compliance Required**

**Keyboard Navigation:**
- Skip-to-content link at top of page (shows on focus)
- All interactive elements reachable via Tab
- Focus states visible: `ring-2 ring-ring ring-offset-2` (defined globally in index.css)
- Modal/dropdown dismiss via Escape key

**ARIA Landmarks:**
- Navigation: `<nav aria-label="Primary navigation">`
- Sidebar: `<aside aria-label="Main navigation">`
- Main content: `<main id="main-content">`
- Active page: `aria-current="page"` on navigation links
- Decorative icons: `aria-hidden="true"`

**Touch Targets:**
- Minimum size: 44x44px (enforced with `min-h-[44px]` on inputs)
- Spacing between touch targets: minimum 8px (gap-3 or more)

**Forms:**
- All labels associated via `htmlFor` / `id`
- Inputs include `aria-label` for screen readers
- Error messages linked via `aria-describedby`

**Color Contrast:**
- Text on background: 4.5:1 minimum (WCAG AA)
- UI components: 3:1 minimum
- Primary blue (`--primary: 221.2 83.2% 53.3%`) meets AA on light backgrounds
- **TODO:** Verify all color combinations meet WCAG AA standards

**Screen Readers:**
- Semantic HTML preferred (`<nav>`, `<main>`, `<article>`)
- Button text describes action ("Close navigation menu", not just "Close")
- Images include descriptive alt text or `aria-label`

**Motion:**
- Respect `prefers-reduced-motion` (TODO: add media query)
- Avoid auto-playing animations longer than 5 seconds

---

**Next Steps:**
- Run `/design-consultation` to establish complete brand identity
- Define specific brand color (currently using Tailwind blue default)
- Create typography scale if needed
- Document all component variants
- Add accessibility standards
