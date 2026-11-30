---
name: Indian Cinema Archive
colors:
  surface: '#131313'
  surface-dim: '#131313'
  surface-bright: '#393939'
  surface-container-lowest: '#0e0e0e'
  surface-container-low: '#1c1b1b'
  surface-container: '#201f1f'
  surface-container-high: '#2a2a2a'
  surface-container-highest: '#353534'
  on-surface: '#e5e2e1'
  on-surface-variant: '#dcc0bd'
  inverse-surface: '#e5e2e1'
  inverse-on-surface: '#313030'
  outline: '#a48b88'
  outline-variant: '#564240'
  surface-tint: '#ffb4ac'
  primary: '#ffb4ac'
  on-primary: '#621010'
  primary-container: '#8c302b'
  on-primary-container: '#ffaca4'
  inverse-primary: '#a03f38'
  secondary: '#d1c5b1'
  on-secondary: '#363021'
  secondary-container: '#4d4636'
  on-secondary-container: '#bfb4a0'
  tertiary: '#cdc6ba'
  on-tertiary: '#343028'
  tertiary-container: '#534f46'
  on-tertiary-container: '#c8c1b5'
  error: '#ffb4ab'
  on-error: '#690005'
  error-container: '#93000a'
  on-error-container: '#ffdad6'
  primary-fixed: '#ffdad6'
  primary-fixed-dim: '#ffb4ac'
  on-primary-fixed: '#410003'
  on-primary-fixed-variant: '#802823'
  secondary-fixed: '#ede1cc'
  secondary-fixed-dim: '#d1c5b1'
  on-secondary-fixed: '#201b0e'
  on-secondary-fixed-variant: '#4d4636'
  tertiary-fixed: '#e9e2d5'
  tertiary-fixed-dim: '#cdc6ba'
  on-tertiary-fixed: '#1e1b14'
  on-tertiary-fixed-variant: '#4a463d'
  background: '#131313'
  on-background: '#e5e2e1'
  surface-variant: '#353534'
typography:
  display-hero:
    fontFamily: Newsreader
    fontSize: 64px
    fontWeight: '400'
    lineHeight: 72px
    letterSpacing: -0.02em
  display-hero-mobile:
    fontFamily: Newsreader
    fontSize: 36px
    fontWeight: '400'
    lineHeight: 44px
    letterSpacing: -0.01em
  headline-lg:
    fontFamily: Newsreader
    fontSize: 40px
    fontWeight: '500'
    lineHeight: 48px
    letterSpacing: -0.015em
  headline-lg-mobile:
    fontFamily: Newsreader
    fontSize: 28px
    fontWeight: '500'
    lineHeight: 34px
    letterSpacing: 0em
  headline-md:
    fontFamily: Newsreader
    fontSize: 28px
    fontWeight: '400'
    lineHeight: 36px
    letterSpacing: 0em
  title-lg:
    fontFamily: Geist
    fontSize: 20px
    fontWeight: '600'
    lineHeight: 28px
    letterSpacing: -0.01em
  title-md:
    fontFamily: Geist
    fontSize: 16px
    fontWeight: '600'
    lineHeight: 24px
    letterSpacing: 0em
  body-lg:
    fontFamily: Geist
    fontSize: 18px
    fontWeight: '400'
    lineHeight: 28px
    letterSpacing: 0.01em
  body-md:
    fontFamily: Geist
    fontSize: 15px
    fontWeight: '400'
    lineHeight: 24px
    letterSpacing: 0em
  body-sm:
    fontFamily: Geist
    fontSize: 13px
    fontWeight: '400'
    lineHeight: 20px
    letterSpacing: 0.01em
  meta-code:
    fontFamily: JetBrains Mono
    fontSize: 12px
    fontWeight: '500'
    lineHeight: 18px
    letterSpacing: 0.04em
  meta-slate:
    fontFamily: JetBrains Mono
    fontSize: 11px
    fontWeight: '600'
    lineHeight: 16px
    letterSpacing: 0.08em
spacing:
  gutter: 1.5rem
  gutter-mobile: 0.75rem
  margin: 3rem
  margin-tablet: 2rem
  margin-mobile: 1rem
  space-xs: 0.25rem
  space-sm: 0.5rem
  space-md: 1rem
  space-lg: 1.5rem
  space-xl: 2.5rem
---

## Brand & Style

This design system translates the physical materiality of Indian independent cinema—35mm celluloid reels, archival film canisters, state censor certificates, screening dockets, and industrial studio production logs—into a rigorous, archival digital environment. The design movement is an intersection of **Industrial Brutalism** and **Restrained Editorial Archival**.

The visual language rejects generic SaaS polish, high-gloss gradients, and tech-neon accents. Instead, it prioritizes utilitarian structure: raw contact-sheet grids, monospaced production metadata, authoritative typographic hierarchy, and tangible archival density. The emotional tone is scholarly, raw, authoritative, and cinematic—positioning film preservation as both cultural monument and active technical document.

## Colors

The palette operates in strict dark mode, establishing an environment reminiscent of a projection booth, darkroom, or archival vault. 

- **Canvas & Surfaces:**
  - Base Background: `#171717` (Deep industrial soot).
  - Surface Raised / Card Container: `#1F1E1D` (Carbonized raw paper).
  - Surface Overlay / Inset: `#262422` (Darkroom contact board).
- **Ink & Typography:**
  - Primary Content & Titles: `#E9E3D7` (Unbleached raw ivory).
  - Secondary Content & Meta: `#9B958A` (Aged concrete grey).
  - Muted Inactive / Borders: `#383531` (Oxidized iron wire).
- **Accents & Annotations:**
  - Archival Red (Primary Accent): `#8C302B` (Nitrate film reel tag, censor stamp, active state indicator).
  - Aged Paper (Secondary Accent): `#C4B9A5` (Production binder tabs, callout badges, parchment contrast).
  - Archival Warning / Nitrate Alert: `#A34A2C` (Oxidized amber/rust used sparingly for technical condition alerts).

## Typography

The typographic engine balances literary authority with cinematic technical precision across three distinct typefaces:

- **Display & Headlines (`Newsreader`):** Editorial, authoritative, and cinematic. Evokes historical cinema manifestos, critical journals, and formal screening programs. Display headlines should leverage italics selectively for non-English film titles or regional transliterations.
- **Narrative & Body (`Geist`):** Pure, neutral, and structurally transparent. Delivers uncompromising legibility for filmsynopses, essays, and director commentary without competing with the display serif.
- **Metadata, Slates & Indices (`JetBrains Mono`):** Rigorous, fixed-pitch, industrial. Used for catalog call numbers, gauge specifications (e.g., `35MM / 1:1.37`), reel counts, sound mix designations, timecodes, and archival accession codes. All slate labels must be styled in uppercase with expanded tracking.

## Layout & Spacing

Layouts follow an architectural, contact-sheet structural grid modeled after physical film negatives and catalog ledgers.

- **Desktop (1200px+):** 12-column rigid grid with `gutter: 1.5rem` and outer margins of `3rem`. Columns form systematic bounding boxes separated by visible, hairline structural dividers.
- **Tablet (768px - 1199px):** 8-column layout with `gutter: 1.5rem` and outer margins of `2rem`. Collapses secondary technical metadata panels beneath the primary archival viewport.
- **Mobile (< 768px):** 4-column layout with `gutter-mobile: 0.75rem` and outer margins of `1rem`. Structural borders remain continuous, transforming horizontal index rows into stacked docket cards.
- **Rhythm & Padding:** Component interiors rely on tight, controlled increments (`space-sm` for slate tags, `space-md` for standard card padding, `space-lg` to separate commentary modules). Elements snap to dense structural blocks rather than floating arbitrarily.

## Elevation & Depth

This design system avoids dropped ambient blur shadows, diffused glow circles, and simulated physical extrusions. Depth is communicated strictly through planar layering, tonal contrast, and low-contrast borders:

- **Structural Outlines:** Surfaces are separated by solid 1px hairline dividers styled in oxidized tone (`#383531`). In high-density indexing, dividers can shift to `#2A2825` to form contact-sheet grids without overpowering the content.
- **Tonal Stepping:**
  - Base: Deepest layer (`#171717`) for primary canvas backgrounds.
  - Level 1: Surface cards and archival cells (`#1F1E1D`).
  - Level 2: Active panels, modal dockets, and inspection overlays (`#262422`).
- **Tactile Insets:** Recessed metadata bays (e.g., film gauge details or technical logs) utilize a 1px border combined with an inner solid fill of `#121212` to create the visual sensation of a stamped slate or mechanical housing.

## Shapes

The shape system is strictly **Sharp (`0`)**. Every element conforms to an absolute 0px border radius.

No pill shapes, soft bubbles, or rounded card corners are permitted. All buttons, inspection viewports, image wrappers, popovers, badges, and modal drawers terminate at 90-degree right angles. This reinforces the physical geometry of 35mm film slides, paper ledger cutouts, filing index cards, and darkroom printing frames.

## Components

### Buttons & Interactive Controls
- **Primary Action (Archival Red):** Solid `#8C302B` background with `#E9E3D7` text in `meta-code`. 0px radius, 1px border in `#8C302B`. Hover state shifts background to `#A33832`; active state downscales brightness.
- **Secondary / Archival Outline:** Transparent background, `#E9E3D7` text, 1px solid `#383531` border. On hover, background shifts to `#1F1E1D` and border illuminates to `#9B958A`.
- **Text Button / Slate Command:** Monospaced (`meta-slate`), uppercase, preceded by an archival glyph (e.g., `[+]` or `->`), rendered in `#9B958A`, switching to `#E9E3D7` on focus/hover.

### Film Slate Chips & Badges
- **Technical Slate Chip:** 1px solid `#383531` frame with `#1F1E1D` background. Content rendered in `meta-slate` using `#C4B9A5` (e.g., `RESTORED 4K`, `35MM NITRATE`, `MONO 1.0`). Padding is compact: `0.2rem 0.5rem`.
- **Status / Censor Tag:** Solid `#8C302B` background with `#E9E3D7` text, indicating restrictions, historical censor marks, or active tape preservation status.

### Contact-Sheet Grid & Media Cards
- **Film Record Card:** Rectangular frame enclosed in a 1px `#383531` outline with a `#1F1E1D` interior. 
- **Poster / Stills Display:** Images are displayed flush within the top boundary of the frame without internal corner curves. Still imagery incorporates a micro 1px inner border (`rgba(255, 255, 255, 0.05)`) mimicking a darkroom slide holder.
- **Card Footer:** Contains monospaced technical metadata (`meta-code`) docked in a distinct 1px upper divider, tracking accession year, director, and physical storage location.

### Input Fields & Search Bars
- **Docket Input:** Single-line or multiline field with `#121212` background, 1px border in `#383531`, and text rendered in `body-md` (`#E9E3D7`). 
- **Placeholder:** Styled in `#9B958A` using `meta-code` typography.
- **Focus State:** Border shifts cleanly to `#8C302B` with zero outer shadow rings.

### Checkboxes & Radio Selection
- **Square Checkbox:** 16px by 16px sharp-edged square. Unchecked: `#121212` background with `#383531` border. Checked: Filled with `#8C302B` bearing a crisp `#E9E3D7` checkmark.
- **Archive Radio Selector:** 16px by 16px sharp outer square. Active selection renders an inner centered 8px square block in `#C4B9A5`.

### Lists & Ledger Indexes
- **Tabular Archive List:** Monospaced data rows separated by 1px horizontal `#2A2825` borders. Alternating hover states illuminate the row to `#1F1E1D`. Columns align strictly across catalog ID, title, year, director, language, and preservation grade.

### Domain-Specific Components
- **Film Slate Header:** A high-contrast rectangular header block displaying catalog number, reel count, safe speed (e.g., `24 FPS`), and sound format arranged in a dense industrial ledger layout.
- **Censor Docket Banner:** An authentic archival callout styled with a `#262422` ground, 1px `#8C302B` left rail border, and dual typography combining `headline-md` for the verdict and `meta-code` for historical gazette citations.