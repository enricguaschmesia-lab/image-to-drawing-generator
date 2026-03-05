# Revised Implementation Plan: Image to Drawing Generator

This document provides a revised version of the implementation plan for the Image to Drawing Generator project. It ensures a sound logical structure, improves the UI design for a professional aesthetic, and expands on technical improvements.

## 1. Project Vision
To create a professional-grade, unified tool that transforms standard photographs into artistically compelling, painterly drawings. The tool will balance automated intelligence (auto-k, adaptive detail) with precise user control through a modern, high-fidelity interface.

## 2. Refined Project Structure
The project will follow a modular Python package structure to ensure maintainability and separation of concerns.

```text
image-to-drawing-generator/
  ├── run.py                      # Main entry point (CLI & UI launcher)
  ├── requirements.txt            # Dependency list
  ├── assets/                     # UI icons, fonts, and example images
  ├── outputs/                    # Default folder for generated results
  ├── tests/                      # Unit and integration tests
  └── src/
      └── imdraw/
          ├── __init__.py
          ├── core/
          │   ├── pipeline.py     # Orchestration of the full process
          │   ├── engine.py       # Core image processing functions
          │   └── config.py       # Configuration schemas (Pydantic/Dataclasses)
          ├── modules/
          │   ├── preprocess.py   # Denoising, resizing, Lab conversion
          │   ├── segments.py     # SLIC and saliency-aware segmentation
          │   ├── palette.py      # K-Means and palette harmonization
          │   ├── stylize.py      # Edge detection and artistic post-processing
          │   └── texture.py      # Grain and brush-stroke texture injection
          ├── interface/
          │   ├── app.py          # Main UI logic (Gradio or Streamlit)
          │   ├── components.py   # Custom UI components (comparison slider, etc.)
          │   └── styles.css      # Custom styling for the UI
          └── utils/
              ├── io.py           # Image loading/saving and alpha handling
              └── metrics.py      # Quality and aesthetic scoring
```

## 3. Revised Implementation Steps

### Step 1: Foundation & Benchmarking
*   **Unified I/O**: Implement a robust `io.py` that handles all common formats, preserves Alpha channels, and manages color space conversions (RGB <-> Lab) consistently.
*   **Benchmark Suite**: Establish a "Gold Standard" set of 15 images (portraits, landscapes, architecture) to validate every change.

### Step 2: Canonical Pipeline Integration
*   Consolidate logic from `quantize_paint_k.py` and `quantize_script.py` into a single, highly configurable pipeline.
*   **Deterministic Execution**: Ensure that providing a fixed random seed yields identical results across runs.

### Step 3: Technical Quality Brainstorming & Improvements (Detailed)
Building on the existing logic, the following improvements are proposed for the processing engine (enhancing Step 4.3 of the original plan):

1.  **Saliency-Aware Detail (Priority)**:
    *   Use a simple saliency map (or edge density map) to adaptively scale the `n_segments` in SLIC. 
    *   *Benefit*: Keeps sharp detail in "focal points" (like eyes in a portrait) while allowing larger, more abstract "brush strokes" in backgrounds.
2.  **Texture & Grain Injection**:
    *   Pure K-Means creates "plastic" flat regions. Introduce a "Canvas Texture" overlay or per-segment subtle noise/jitter.
    *   *Benefit*: Breaks the "digital" look and mimics physical media.
3.  **Artistic Palette Harmonization**:
    *   Optionally nudge the K-Means centroids toward artistic color harmonies (e.g., slightly increasing saturation in shadows or shifting colors toward a complementary scheme).
4.  **Directional Edge Stylization**:
    *   Instead of simple Canny lines, use the local gradient direction to orient "brush-stroke" edges, giving them a tapered, hand-drawn appearance.
5.  **Multi-Scale Median Filtering**:
    *   Apply median filters of varying radii based on segment size to smooth out "salt and pepper" noise without losing structural boundaries.

### Step 4: High-Fidelity UI Implementation
Refactor the UI to prioritize the "Art Studio" aesthetic and user workflow.

---

## 4. UI/UX Design Specification (Revised)

### 4.1 Design Philosophy: "The Artist's Workbench"
The UI should feel like a professional creative tool (similar to Lightroom or Figma), not a basic script wrapper.

*   **Color Palette**: 
    *   Primary Background: Deep Slate (`#1A1C1E`) to make the artwork "pop".
    *   Surface/Cards: Charcoal (`#2D2F31`).
    *   Accent: Electric Indigo (`#6366F1`) for primary actions.
    *   Success: Emerald (`#10B981`).
*   **Typography**:
    *   UI Elements: `Inter` (Clean, modern sans-serif).
    *   Headings: `Playfair Display` (Elegant serif to evoke an artistic feel).

### 4.2 Interactive Components
1.  **The "Curtain" Comparison Slider**:
    *   The central preview will feature a vertical divider that users can drag left/right to see the "Before" and "After" in real-time.
2.  **Preset Visual Cards**:
    *   Instead of a dropdown, use a horizontal gallery of "Preset Cards" with thumbnail previews (e.g., "Impressionist", "Modernist", "Sketchbook").
3.  **Live Parameter "Mini-Preview"**:
    *   When adjusting advanced sliders (like compactness), a small 256x256 crop of the center of the image updates instantly to show the effect without re-processing the whole image.
4.  **Progressive Loading**:
    *   Show a multi-stage progress bar: `[Smoothing...] -> [Segmenting...] -> [Painting...] -> [Finalizing...]`.

### 4.3 Layout Wireframe (Enhanced)

```text
+----------------------------------------------------------------------------------+
|  🎨 IMDRAW STUDIO | [Open File] [Save Art] [Share]              [?] [Settings]    |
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
|  - Edge Definition     [--|----] 40|  [ Zoom 100% ] [ Fit ] [ Compare: Side-by-Side ] |
|                                    |                                             |
|  ADVANCED (Collapsible)            |  TIMELINE / HISTORY                         |
|  > Denoising                       |  [ Original ] -> [ Preset: Bold ] -> [ Current ] |
|  > SLIC Parameters                 |                                             |
|  > Color Harmonization             |  [ GENERATE MASTERPIECE ]                   |
|                                    |                                             |
+------------------------------------+---------------------------------------------+
| Status: Ready                      | Processing Time: 1.2s | Res: 3000x2000px    |
+----------------------------------------------------------------------------------+
```

---

## 5. Validation & Testing Strategy
*   **Visual Regression Testing**: Every significant change to the engine must be compared against the baseline using a structural similarity index (SSIM) and manual artistic review.
*   **Edge Case Handling**: Specifically test images with high transparency (PNG), extremely low contrast, and ultra-high resolution (8K+).
*   **Performance Budget**: Processing a 1080p image should take less than 3 seconds on a modern CPU.

## 6. Milestone Schedule
*   **Week 1**: Core Refactor & Saliency Integration.
*   **Week 2**: Texture Engine & Palette Harmonization.
*   **Week 3**: UI Prototype (Layout & Comparison Slider).
*   **Week 4**: Polishing, Presets, and Documentation.

## 7. Definition of Done
*   A single `run.py` that launches a professional dark-themed UI.
*   The processing engine outperforms the original `quantize_paint_k.py` in artistic quality (validated by benchmark).
*   Code is fully documented and passes all `pytest` suites.
