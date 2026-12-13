# gfx-research-alpha

[![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C.svg)](https://en.cppreference.com/w/cpp/20)
[![OpenGL 4.6](https://img.shields.io/badge/OpenGL-4.6-5586A4.svg)](https://www.opengl.org/)
[![CMake](https://img.shields.io/badge/CMake-3.25%2B-064F8C.svg)](https://cmake.org/)

A deferred transparency renderer for comparing bounded material sampling with depth peeling and weighted blended order-independent transparency. The gallery uses Depth-Binned WPDT with a maximum 4 × 4 pattern.

[Scenes](#scenes) · [Method](#method) · [Build](#build) · [Controls](#controls) · [Experiments](#experiments) · [References](#references)

| Glass Iris | Mountain Relief |
|:---:|:---:|
| [![A translucent multicolored iris in the Sponza atrium.](docs/glass-iris.webp)](docs/glass-iris.webp) | [![A layered mountain relief framed by the Sponza colonnade.](docs/mountain-relief.webp)](docs/mountain-relief.webp) |
| Inspect the overlap of the glass petals at the hub. | Follow the translucent layers along the treetops. |

Select either render to open the full 3840 × 2160 image.

## Scenes

In **Method** open **Geometry** and pick *Gallery / Glass iris* or *Gallery / Mountain relief*. **Figure preset** restores the camera, material and lighting. **Detail** moves closer. **F9** saves the frame without controls. The background uses Sponza from the Base assets. The foreground meshes are generated locally.

The exporter captures both installations with 64 lights, SSAO off and fixed opacity per scene. It saves depth peeling, WBOIT, eight-layer WBOIT, Depth-Anchored WPDT (effective side at most three), Depth-Binned WPDT (maximum kernel 4×4) and an overdraw map. The `comparison.csv` file reports linear foreground RGB RMSE against the count-checked peel result. Before using a comparison, check `reference_valid=1` in `frames.csv`. The exporter compares the per-pixel layer count with an independent overdraw pass and checks for overflow. The gallery runs independently of the timed experiments.

The smoke, quick and stress profiles use the requested opacity and capture flag. Check the manifest when comparing older results since some earlier versions set opacity to 0 or 1 in those profiles.

### Export

Run either command in PowerShell from the project root after building. The script defaults to 3840 × 2160. Use `-Width 1920` for a quick check or `-Exe` to select another executable.

```powershell
.\export_gallery.ps1
.\out\build\gfx-research-alpha.exe --gallery=3840 --gallery-out=results/gallery
```

## Method

Depth-Binned WPDT distributes material samples over a bounded screen-space pattern. It groups contributions by depth before resolving color and coverage. Switch to Depth-Anchored or Weighted WPDT to compare the effect of this grouping. The quality checks use depth peeling and a separate per-pixel fragment count.

### Publication scenes

All scenes are part of **Tests > Publication test**. The suite includes the following complex scenes:

| Geometry ID | Scene |
|---|---|
| 9 | Four intersecting translucent spheres |
| 10 | Intersecting Dragon, Suzanne, Teapot and sphere |
| 11 | Rabbit and two glass spheres; loads `assets/bunny.obj` if supplied, otherwise a built-in procedural ellipsoid rabbit (not the Stanford Bunny) |
| 12 | Smoke-like translucent cylindrical billboards; 4-24 layers |
| 13 | Dense foliage cards; 4-24 layers |
| 14 | Mixed translucent meshes and smoke-like cards |
| 15 | Three nonintersecting parallel planes for sorting validation |

New scenes use constant material opacity .139/.55 (soft smoke and foliage apply their own alpha field) and 64/256 point lights, with full reference and nine comparison variants. Smoke is a surface-based approximation, not volumetric scattering. Models can contain multiple fragments mapped to one surface ID; this is a known limitation of the 63-slot representation, not a guarantee of correct arbitrary-mesh transparency. Closed meshes use front/back IDs. The reference uses up to 64 depth peels and an overflow probe for the new scenes. New scenes use strict representable-depth ordering; original scenes retain the previous 2e-7 separation for compatibility. Equal-depth or skipped fragments are detected by the independent count audit. Invalid references are excluded, not silently corrected. Reference rendering is not included in timing. Empty ROI and overflow references must be excluded from quality aggregation.

The object-sorted forward baseline now sorts back-to-front by camera-space center depth (`clip.w`), not Euclidean distance. Object sorting remains approximate for intersecting/concave meshes. The unified suite measures each baseline once per case. For previously collected paper and scenes runs using the corrected baselines, use the paper run for overlapping keys and the scenes run for E11-E13. Do not treat repeated keys as independent trials. Check the central parallel-plane validation case against depth peeling before drawing conclusions. Layered WBOIT now clamps distances beyond its configured Gaussian-bin span to its far boundary, so distant layers retain a color contribution. WBOIT and Layered WBOIT are implementation-specific weighting/binning variants, not bit-exact reproductions of papers. All other original timings remain separate historical runs; report acquisition conditions.

The diagnostic overdraw pass counts rasterized transparent fragments that pass opaque-depth and material-alpha tests (alpha > .001), independently of WPDT selection; it runs outside the benchmark timer. `overdraw.csv` gives full-frame and covered-pixel means, covered P95/max, fragment counts and duplicate-slot statistics. A duplicate slot may be caused by multiple intersections of a complex mesh. PFM maps store exact integer counts. Each selected capture and every E12-overdraw scene automatically gets `-overdraw.png` (heatmap) and `-overdraw-overlay.png` (over the reference scene). The fixed ramp is black=0, blue=1, cyan=4, green=8, yellow=16, red=24, magenta=32+; counts above 32 saturate visually but remain exact in PFM. This is pixel-level material/opaque-depth-filtered transparent overdraw, not RenderDoc 2x2 quad overdraw or actual shader-invocation counts. The count of accumulated depth-peel fragments is independently checked against the raster count at every pixel; mismatches invalidate the reference in quality.csv and temporal.csv. The additional diagnostic target is allocated at 4 B/pixel in the testbed, but only written during reference validation outside timing. `sample_workload.csv` counts actual valid, opaque and transparent G-buffer samples from the final frame, **not** hardware fragment-shader invocations; comparing it to the overdraw fragment count illustrates the shading sample budget. `tools/plot_overdraw.py` creates comparable heatmaps. Memory numbers are nominal formats, not VRAM residency or measured bandwidth.

### Experimental SSAO compatibility

Use **Method > SSAO (experimental)** for WPDT: Off, Naive SSAO, Alpha-weighted SSAO. The default is the lit scene with SSAO applied. Use `SSAO strength` (0-1, default 0.75); `AO mask preview only` is a separate, display-only view of the raw sampled AO mask. It does not replace lit data, contaminate the history or change benchmark captures. Both AO variants perform the same 12 fixed screen-space taps, using world-space position/normal, a .6-unit radius and an angular bias; the weighted variant scales occluders tagged as transparent by their stored opacity. AO modulates the lit RGB by mix(1, AO, strength) before WPDT resolve. This intentionally visible artistic modulation is not a physically exact ambient-only lighting model. No additional geometry or lighting pass is introduced; a diagnostic R16F AO texture adds 2 B/pixel when active. This is a simple diagnostic heuristic, not a physically correct transparency-aware multilayer AO algorithm. It cannot recover geometry absent from the G-buffer, and screen-space tap distances are not resolution invariant. It is not compared against an AO-off image as a quality reference.

The SSAO experiment is included in the unified Publication test (360 trials). The experiment compares AO off/naive/weighted for Anchored, Binned and Binned Temporal across spheres, intersecting models, smoke and foliage. AO-on cases export HDR/PNG and raw sampled AO PFM, but intentionally have no depth-peel quality rows. Raw AO PFM is a single-frame sample map, not the temporally reconstructed AO result. Timings include AO computation in the deferred lighting stage. Temporal history resets when AO mode or strength changes; mask preview does not reset or modify history. All other experiments force AO off. No AO-on results were included in the supplied paper and scenes archives.

The packing helper includes CSVs, metadata, PNG comparisons, overdraw and AO PFM maps; full HDR captures remain on disk for independent analysis. For the article, use matched benchmark captures, not interactive GUI screenshots.

## Build

Use CMake 3.25 or newer, a C++20 compiler, Ninja, Python 3.10 or newer and a desktop OpenGL 4.6 driver. CMake detects a sibling `gfx-research-base` checkout and downloads missing dependencies into its `thirdparty` directory. Restore the models and textures under `gfx-research-base/assets/models` first. In the five-project archive, run `py restore.py --assets-only` from `Rebuild`.

```powershell
python -m pip install jinja2
cmake -S . -B out/build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build out/build --parallel
ctest --test-dir out/build --output-on-failure
.\out\build\gfx-research-alpha.exe
```

Run these commands from the repository root. For a different Base location, pass `-DGFX_RESEARCH_BASE_LOCAL_PATH=path/to/gfx-research-base` at configuration time. On Linux, launch `./out/build/gfx-research-alpha`.

## Controls

Open **Method** to select the geometry, transparency technique and pattern. **Figure preset** restores the publication view and **F9** saves the displayed frame. Open **Tests** and choose **Publication test** for the measured suite.

The full benchmark requires Sponza, curtain/foliage textures, Dragon, Suzanne and Teapot. Missing assets cause an explicit error. Other optional model availability is recorded in the manifest. Each GUI run creates a separate output directory under `results/benchmark`.

## Experiments

Use the preview first to check the selected assets. Then run the complete suite in a new output directory.

```powershell
.\out\build\gfx-research-alpha.exe --benchmark-paper-preview --benchmark-output=results/preview
.\out\build\gfx-research-alpha.exe --benchmark-paper --benchmark-output=results/paper-amd
python tools/analyze_pattern.py results/paper-amd
python -m pip install matplotlib
python tools/plot_publication.py results/paper-amd
```

Use a new empty directory per run. Optional Windows runner records CPU/GPU/OS metadata and runs the analyzer:

```powershell
.\tools\run_publication.ps1 -Exe .\out\build\gfx-research-alpha.exe -Output results/paper-amd
```

Individual experiment (same parameters, not a reduced benchmark):

```powershell
.\out\build\gfx-research-alpha.exe --benchmark-paper --benchmark-experiment=E2-light --benchmark-output=results/e2-amd
```

The unified suite has **5,735 method/repeat trials, 120 warm-up frames, 300 measured frames and 5 repeats** (2,408,700 warm-up and timed frames, plus stage, reference and sequence work). The optional CLI-only preview has 105 trials, 4 warm-up and 5 timed frames, and is a functional check, not publication evidence. The full suite can be expensive in elapsed time, memory and storage; split by experiment if necessary. Do not mix preview results with full data. Stop creates a completion marker; the analyzer rejects incomplete runs by default. No resume-in-place is implemented.

### Experiment design

Each scene/parameter configuration has a unique pair ID. All compared methods share camera, geometry, material, opacity, lights, resolution and assets. Method order is deterministically shuffled within scene/repeat blocks. Depth-anchored kernels above 3 are not repeated. For non-stack geometries `layers=0` means the parameter is not applicable, not absence of transparency. Leaf geometry forces its leaf alpha field and therefore is tested only once in the spatial sweep.

| Experiment | Settings | Trials |
|---|---|---:|
| E1-depth | 1, 2, 4, 8, 16, 24 parallel surfaces; includes timed 24-peel baseline | 360 |
| E2-light | 1, 8, 16, 32, 64, 128, 256 lights; 24 layers | 385 |
| E3-resolution | 720p, 1080p, 1440p, 2160p; 24 layers | 220 |
| E4-opacity | .05, .15, .30, .50, .55, .70, .85, .95; 24 layers | 440 |
| E5-spatial | Panel, sphere, leaf, depth step, mixed, angled plates, stack; constant, gradient, leaf and high-frequency alpha; additional 24 intersecting plates and thin cards | 1595 |
| E5-background | Sponza on/off, angled plates; optional other models remain | 110 |
| E5-kernel | N=2,3,4,5,8 for weighted/binned, N=2,3 for anchored | 60 |
| E6-temporal | 32-frame static convergence and deterministic object motion, fixed central camera; 640x360 | 110 |
| E9-ablation | 3 opacities, 6 resolve variants; 24 layers | 90 |
| E7-memory | Automatic nominal texture accounting for every unique case | Included |
| E8-pipeline | 16 separate timestamp samples per stage per repeat | Included |
| E10-cross-GPU | Repeat suite unchanged on AMD/NVIDIA/Intel as available | External hardware |
| E11-objects | Six complex scenes, two opacities, 64/256 lights, nine methods | 1080 |
| E12-overdraw | Smoke and foliage, 4/8/16 layers, nine methods | 270 |
| E13-sort-check | Three parallel planes, central camera, three methods | 15 |
| E14-ssao | AO off/naive/weighted, four scenes, two opacities, three methods | 360 |
| E15-resolution-detail | Stack, spheres, smoke, foliage; 720p-4K, 256 lights, alpha .139, eight methods (includes Binned 4x4 and temporal) | 640 |

E6 main GPU timings are measured with a fixed pose; the motion/convergence sequence is a separate **quality** experiment. It does not report dynamic-frame timing. Motion vectors/reprojection are intentionally absent in the frozen algorithm. Temporal history resets on camera/object motion, and the CSV records the actual history length. Each sequence frame has a matching depth-peeled reference; temporal residual RMSE is the change in signed image error from the preceding frame, not raw frame difference. Frame 0 has no prior frame and reports NaN.

#### Methods

Main sweeps include weighted, anchored, binned, existing WBOIT and 8-bin layered WBOIT, object-sorted forward, hybrid 2-peel + WBOIT, deferred screen-door and single-sample stochastic alpha, and each deferred dither with a simple 3x3 filter. Depth peeling is also timed in E1. Other original methods (fixed-order forward, raw forward screen-door, forward stochastic) remain interactive and in preview where appropriate. Temporal WPDT variants appear in E6.

The stochastic baseline uses independent per-pixel/per-surface hashing and nearest accepted fragments. It is a **single-sample, static stochastic alpha baseline**, not a reproduction of multisampled Stochastic Transparency. The hybrid baseline extracts two nearest depth layers, accumulates their exact front-to-back premultiplied color and opacity, and blends a WBOIT tail behind them. It is a practical hybrid implementation, not a verbatim reproduction of Maule et al. The deferred dither baselines use one G-buffer and one lighting pass, matching the central resource constraint of DA-WPDT. Their optional simple 3x3 spatial box filter is an intentionally basic comparison, not a state-of-the-art edge-aware reconstruction. Existing WBOIT/layered WBOIT implementations retain their existing weight/partition choices; conclusions must identify these configurations rather than claim superiority over every possible implementation.

#### Resolve-only ablations

The regular DA-WPDT shader is used for ablation 0; a separate shader implements other modes. Its mode 0 was numerically verified to match the original.

| ID | Change |
|---|---|
| 0 | Full DA-WPDT |
| 1 | Only first anchor in composition; second and recovered anchors omitted |
| 2 | Two exact-ID anchors; no two additional recovered anchors |
| 3 | Residual opacity assigned the background color instead of residual estimate |
| 4 | Disable destination membership rejection in transparent gather |
| 5 | Disable opaque depth-plane slope compensation |

These isolate reconstruction choices. Capture, coverage, memory layout and depth-key generation are intentionally unchanged, so do not claim these variants measure the cost of eliminating anchor atomics or shared memory. A full single-anchor capture ablation and a no-shared-memory equivalent would require separate algorithm implementations and are not provided.

### Timing, quality and memory methodology

- Main elapsed GPU query includes all method-specific geometry, opaque and transparent rasterization, lighting, resolve and history, but excludes display, UI, readback, capture, CPU metrics and reference rendering. Synchronous query result retrieval is outside the GPU interval. These are GPU pipeline times, not end-to-end application FPS. Record hardware/driver, compiler options, GPU power/clock settings separately.
- Stage profiling uses separate timestamp trials, not instrumentation inside the main timed loop. Stage 0 opaque attributes, 1 coverage/depth anchors, 2 capture, 3 deferred lighting, 4 resolve/history. For forward/WBOIT/hybrid/peeling, stage 4 includes all transparent work (including transparent lighting and composition); it is not directly equivalent to WPDT resolve alone. Absent stages are omitted, not measured as zero.
- Reference: 24 front-to-back depth peels, with an additional 25th-layer occlusion-query probe outside timing. A positive probe or per-pixel mismatch between independently counted and peeled fragments marks the comparison invalid. The count check detects missing equal-depth or epsilon-merged fragments, but does not disambiguate their colors or ordering; peeling also uses half-float accumulation, so this is a bounded numerical reference, not an arbitrary exact solution. Alpha <=0.001 is omitted by the reference. Depth ties, normal/material quantization and half-float precision are limitations.
- HDR linear RGB RMSE, relative RMSE, scene-peak PSNR, gradient RMSE, global luminance SSIM, ROI RMSE and edge RMSE. ROI is reference opacity >0.001. Edge band is within two pixels of an ROI change or opacity difference >0.1. Empty ROI/edge scores are NaN. Local SSIM uses 11x11 Gaussian (sigma 1.5), valid windows and fixed per-channel Reinhard x/(1+x) mapping followed by luminance. MS-SSIM uses 5 levels with standard weights and 2x2 average downsampling (valid-window implementation, negative mean CS clipped before fractional exponent). Both report full-image scores; local ROI SSIM is also available. This is a specified mapped-luminance variant, not HDR perceptual calibration.
- Alpha RMSE/MAE and coverage leakage/missing fractions are reported where the method exposes an alpha estimate. The stochastic/dither values are binary coverage or filtered coverage, not physical opacity. Forward methods without alpha metadata report NaN. Coverage fractions use all image pixels as denominator. Temporal metadata is current-frame coverage, not history-averaged opacity.
- Memory reports nominal active render-target bytes per pixel and full testbed allocated texture bytes based on formats/dimensions. Includes the testbed diagnostic outputs where used. It is not measured VRAM residency, allocator overhead, compression, shader scratch memory or asset memory. All testbed baseline buffers are allocated even when unused. On 4K the full target allocation can be substantial.
- Paired speedup = WBOIT median GPU ms / tested median GPU ms for same scene and repeat. Confidence intervals are 95% percentile bootstrap over the five paired repeat-level medians (descriptive, limited n); frames are not treated as independent experimental replicates. Do not infer universal superiority from an aggregate of unlike cases.

### Outputs

`plan.csv`, `manifest.txt`, `status.txt`, `timing_raw.csv`, `timing_summary.csv`, `quality.csv`, `pipeline_stages.csv`, `memory.csv`, `temporal.csv`, `captures/*.pfm` and `*.png` (selected static scenes). HDR PFM is authoritative for captures; PNG is for visual inspection. Reference HDR and reference opacity PFM are included for captured scenes. `hardware.txt` is generated by Windows runner. The analyzer creates `validation.txt`, `publication_cases.csv`, `experiment_summary.csv`, `stage_summary.csv`, `temporal_summary.csv`. `--allow-partial` is exploratory only. The optional plot script generates PNG and SVG scaling graphs. Keep the raw measurements and the manifest with the entire run directory.

### Verification status

```sh
cmake -S . -B out/cpu-tests -DGFX_ALPHA_TESTS_ONLY=ON -DCMAKE_BUILD_TYPE=Release
cmake --build out/cpu-tests
ctest --test-dir out/cpu-tests -V
python -m pip install numpy
python tests/publication_gl_test.py
python tests/additional_gl_test.py
```

A Linux smoke test on Mesa llvmpipe built the viewer, loaded Sponza, ran three UI frames and produced twelve 640 × 360 gallery images. The exported depth-peeling controls passed the overflow and count checks. These checks cover initialization and a small gallery run. Timing and visual quality on other hardware require measurements on that hardware.

### Final diagnostic and baseline checks

Independent CPU tests cover math, plans, metrics and diagnostic PNG encoding. `tests/baseline_gl_test.py` exercises sorted forward, depth peeling (including counted layers), WBOIT, Layered WBOIT far-tail handling, and matched forward/deferred dither. `tests/additional_gl_test.py` checks actual AO-lit RGB modulation and overdraw. These headless tests do not replace the target-GPU scene previews. The full application requires the pinned external base.

## References

1. [McGuire and Bavoil, Weighted Blended Order-Independent Transparency](https://jcgt.org/published/0002/02/09/), JCGT, 2013.
2. The repository includes the analysis script `tools/analyze_pattern.py` and the plotting script `tools/plot_publication.py`.
