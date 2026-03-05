# Updated Implementation Plan: Image to Drawing Generator

## 1. Critical Assessment of `REVISED_IMPLEMENTATION_PLAN.md`

### What the revision improved
- It introduced a stronger modular architecture (`core`, `modules`, `interface`, `utils`) that is easier to scale.
- It upgraded the product vision from "script" to "creative tool," which aligns with the UX goal.
- It proposed high-impact image-quality ideas in Step 3 that go beyond plain quantization.
- It provided a clearer UI identity and advanced interaction model (comparison slider, preset cards, staged progress).

### Risks and gaps identified
- Several Step 3 ideas are compute-heavy; without gating they can hurt responsiveness.
- Artistic features (texture, harmonization) can over-stylize images if not bounded.
- Dark UI choices require strict accessibility tuning to maintain contrast and keyboard clarity.
- The plan was strong conceptually, but needed explicit validation criteria and rollout order to reduce risk.

### Decision after assessment
- All UI choices in the revision are accepted as required.
- All Step 3 brainstormed engine ideas are accepted as required.
- Additional ideas are added below, but all quality changes are controlled by measurable acceptance tests and can be toggled.

## 2. Unified Target Architecture (Accepted + Finalized)

```text
image-to-drawing-generator/
  run.py                          # Single entrypoint (UI default, CLI optional)
  requirements.txt
  pyproject.toml                  # Optional packaging metadata
  README.md
  assets/
    fonts/
    icons/
    examples/
  outputs/
    baseline/
    improved/
    .gitkeep
  tests/
    test_pipeline_smoke.py
    test_alpha_preservation.py
    test_determinism.py
    test_auto_k_bounds.py
    test_performance_budget.py
  src/
    imdraw/
      __init__.py
      core/
        config.py                 # Dataclasses/Pydantic schemas and validation
        engine.py                 # Canonical processing engine
        pipeline.py               # End-to-end orchestration
      modules/
        preprocess.py             # resize, bilateral, TV denoise, color prep
        segments.py               # SLIC + saliency-aware segment scaling
        palette.py                # KMeans, auto-k, harmonization
        stylize.py                # edges, directional stylization, median passes
        texture.py                # canvas grain and brush-like texture injection
      interface/
        app.py                    # Gradio/Streamlit app
        components.py             # curtain slider, mini-preview, timeline widgets
        styles.css                # custom dark theme styles
      utils/
        io.py                     # load/save, alpha preservation, format handling
        metrics.py                # SSIM, edge retention, flatness, runtime metrics
        profiling.py              # stage timing hooks
```

Single endpoint contract:
- `python run.py` launches UI.
- `python run.py --cli ...` runs command-line processing.
- `python run.py --benchmark` runs evaluation suite.

## 3. Implementation Steps (Updated)

### Step 1: Foundation, Baseline, Reproducibility
- Build robust `utils/io.py` for RGB/RGBA handling, metadata-safe load/save, and deterministic resizing.
- Freeze benchmark set (minimum 15 images): portraits, landscapes, architecture, low-contrast, transparent PNG, high-res.
- Reproduce current best outputs from `quantize_script.py` and `quantize_paint_k.py` into `outputs/baseline/`.
- Store baseline config JSON per image.

Deliverable: reproducible benchmark baseline and I/O foundation.

### Step 2: Canonical Pipeline Integration
- Merge duplicated logic into one engine flow:
  1. Load (+ alpha)
  2. Optional preview/downscale strategy
  3. Preprocess (bilateral + optional TV)
  4. Segmentation (SLIC)
  5. Segment-mean Lab palette quantization
  6. Optional post smoothing
  7. Optional edge and stylization passes
  8. Recompose alpha, save
- Enforce deterministic execution via fixed seed path.

Deliverable: one production pipeline used by both UI and CLI.

### Step 3: Technical Quality Improvements (All Revised Ideas Accepted + New Ideas)

#### Accepted revised ideas (must implement)
1. Saliency-aware detail allocation (adaptive `n_segments` by saliency/edge density).
2. Texture and grain injection to reduce plastic flat regions.
3. Artistic palette harmonization (controlled centroid nudging).
4. Directional edge stylization using local gradient direction.
5. Multi-scale median filtering based on segment size.

#### Additional ideas added
6. Edge-aware color bleed: slight anisotropic color spread along dominant local orientation to mimic brush blending.
7. Adaptive denoise by local entropy: stronger smoothing in noisy texture regions, weaker near structural edges.
8. Tone-preserving luminance remap: preserve original luminance ranking after quantization to reduce muddy midtones.
9. Palette stability selector: run multiple small KMeans initializations and keep the best by compactness + edge retention.
10. Highlight/shadow micro-contrast guard: mild local contrast recovery after stylization to avoid flat lighting.

#### Rollout and safety rules
- Each idea is introduced behind a config toggle.
- Each idea is promoted to default only if benchmark quality improves with no visible artifact regressions.
- If inconsistent, keep in Advanced UI only.

Deliverable: validated quality stack with controlled defaults.

### Step 4: High-Fidelity UI Implementation (All Revised Choices Accepted)
- Implement "Artist's Workbench" UI concept exactly as revised.
- Build complete workflow: open image -> adjust -> generate -> compare -> save/share.

Deliverable: polished, accessible UI wired to canonical engine.

### Step 5: Validation, Performance, Hardening
- Add unit + integration + visual regression tests.
- Add transparent PNG, low-contrast, and 8K stress tests.
- Add stage-level timings and enforce performance budgets.

Deliverable: reliable and performant release candidate.

### Step 6: Documentation and Packaging
- Document presets, advanced controls, and expected quality/performance tradeoffs.
- Provide before/after gallery and benchmark report.

Deliverable: complete project handoff package.

## 4. UI/UX Design Specification (Accepted from Revision)

### 4.1 Design Philosophy: "The Artist's Workbench"
- The interface should feel like a professional creative application, not a script shell.

### 4.2 Visual Direction (Accepted)
- Primary Background: Deep Slate `#1A1C1E`
- Surface/Cards: Charcoal `#2D2F31`
- Accent: Electric Indigo `#6366F1`
- Success: Emerald `#10B981`
- Typography (UI): `Inter`
- Typography (Headings): `Playfair Display`

### 4.3 Core Interactive Components (Accepted)
1. Curtain comparison slider (real-time before/after drag divider).
2. Preset visual cards (thumbnail cards, not dropdown).
3. Live parameter mini-preview (256x256 center crop updates quickly).
4. Progressive multi-stage processing status:
   - `[Smoothing...] -> [Segmenting...] -> [Painting...] -> [Finalizing...]`

### 4.4 Layout Wireframe (Accepted)
```text
+----------------------------------------------------------------------------------+
|  IMDRAW STUDIO | [Open File] [Save Art] [Share]                  [?] [Settings] |
+------------------------------------+---------------------------------------------+
|  ADJUSTMENTS                       |  CANVAS                                     |
|                                    |                                             |
|  [ PRESETS ]                       |  +---------------------------------------+  |
|  +--------+ +--------+ +--------+  |  |                |                      |  |
|  | Soft   | | Bold   | | Sketch |  |  |     BEFORE     |        AFTER         |  |
|  +--------+ +--------+ +--------+  |  |                |                      |  |
|                                    |  |                |<---[DRAG]--->        |  |
|  BASIC CONTROLS                    |  |                |                      |  |
|  - Palette Size (k)    [--|----] 18|  |                |                      |  |
|  - Detail Level        [----|--] 65|  +---------------------------------------+  |
|  - Edge Definition     [--|----] 40|  [ Zoom 100% ] [ Fit ] [ Compare Mode ]    |
|                                    |                                             |
|  ADVANCED (Collapsible)            |  TIMELINE / HISTORY                         |
|  > Denoising                       |  [ Original ] -> [ Preset: Bold ] -> [Current]|
|  > SLIC Parameters                 |                                             |
|  > Color Harmonization             |  [ GENERATE MASTERPIECE ]                   |
|                                    |                                             |
+------------------------------------+---------------------------------------------+
| Status: Ready                      | Processing Time: 1.2s | Res: 3000x2000px    |
+----------------------------------------------------------------------------------+
```

### 4.5 Accessibility and Usability Constraints
- Full keyboard operation for every control.
- WCAG-compliant contrast on dark theme.
- Visible focus rings and clear state labels.
- ARIA live regions for stage progress.
- Error messages with corrective actions.
- Mobile fallback layout: stacked controls -> canvas -> actions.

## 5. Presets and Parameter Strategy

Presets (card-based):
- `Soft`: more smoothing, softer edges, subtle texture.
- `Bold`: stronger edges, lower palette count, higher abstraction.
- `Sketch`: directional edges emphasized, lighter color harmonization.
- `Balanced` (default): conservative settings for general photos.

Control tiers:
- Basic: preset, palette size, detail level, edge definition, generate.
- Advanced: auto-k bounds, compactness, bilateral/TV, harmonization strength, texture amount, directional edge gain, seed.

## 6. Validation and Acceptance Criteria

### Quality metrics
- SSIM against baseline output (regression guard).
- Edge retention score on strong contour masks.
- Flatness/noise score inside low-gradient regions.
- Palette compactness and stability across reruns.
- Optional subjective vote sheet for manual art-quality review.

### Performance budgets
- 1080p full render target: < 3.0 seconds on modern CPU.
- Mini-preview update target: < 350 ms.
- 8K image support with graceful progress and memory safeguards.

### Promotion rule for new enhancements
- New feature becomes default only if benchmark aggregate improves and no major artifact increase is observed.

## 7. Milestones

1. Week 1: Core refactor, deterministic pipeline, benchmark harness.
2. Week 2: Saliency, texture, harmonization, directional edges, multi-scale median.
3. Week 3: Additional enhancements (ideas 6-10), stabilization, config tuning.
4. Week 4: Full UI implementation (dark theme, cards, curtain slider, mini-preview, timeline).
5. Week 5: Test hardening, performance tuning, documentation and release prep.

## 8. Definition of Done

- A single `run.py` endpoint launches a professional dark-themed UI and supports CLI mode.
- Codebase is unified with no duplicated legacy pipeline paths.
- All accepted Step 3 ideas are implemented (default or advanced toggle).
- UI includes all accepted revised components and interaction patterns.
- Benchmark report shows improved or equal quality over prior best scripts.
- Test suite passes (smoke, determinism, alpha, bounds, performance).
