# gfx-research-alpha v7.0.0

**Depth-Anchored Weighted Pattern-Based Deferred Transparency**

Publication experiment release. The v6 DA-WPDT algorithm is frozen: every one of the 32 original GLSL files is byte-identical to v6. New shaders implement comparison methods and explicitly separate resolve-only ablations. The default interactive method remains Depth-Anchored WPDT, N=3. See `results/verification/legacy_v6_README.md` for the algorithm, implementation details and known limitations.

## Build and run

Requires CMake 3.25+, C++20, OpenGL 4.6 and the original pinned `gfx-research-base` checkout (not included). On Windows, for example:

```powershell
cmake -S . -B out/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGFX_RESEARCH_BASE_LOCAL_PATH=../gfx-research-base
cmake --build out/build --parallel
ctest --test-dir out/build --output-on-failure
.\out\build\gfx-research-alpha.exe
```

Omit the local path option if the dependency can be fetched through CPM. Use the same binary, asset versions, GPU driver settings, power state and release compiler settings on each device. In the GUI select **Tests > Publication preview** first. Then select **Publication test**. Full benchmark requires Sponza and curtain/foliage textures; missing assets cause an explicit error. Other optional model availability is recorded in the manifest. Each GUI run creates a separate output directory under `results/benchmark`.

CLI alternatives:

```powershell
.\out\build\gfx-research-alpha.exe --benchmark-paper-preview --benchmark-output=results/preview-v7
.\out\build\gfx-research-alpha.exe --benchmark-paper --benchmark-output=results/paper-amd-v7
python tools/analyze_pattern.py results/paper-amd-v7
python -m pip install matplotlib
python tools/plot_publication.py results/paper-amd-v7
```

Use a new empty directory per run. Optional Windows runner records CPU/GPU/OS metadata and runs the analyzer:

```powershell
.\tools\run_publication.ps1 -Exe .\out\build\gfx-research-alpha.exe -Output results/paper-amd-v7
```

Individual experiment (same parameters, not a reduced benchmark):

```powershell
.\out\build\gfx-research-alpha.exe --benchmark-paper --benchmark-experiment=E2-light --benchmark-output=results/e2-amd
```

The full suite has **3,700 method/repeat trials, 120 warm-up frames, 300 measured frames and 5 repeats** (1,554,000 warm-up and timed frames, plus stage, reference and sequence work). Preview has 32 trials, 4 warm-up, 5 timed frames, 320x240; it is a functional check, not publication evidence. The full suite can be expensive in elapsed time, memory and storage; split by experiment if necessary. Do not mix preview results with full data. Stop creates a completion marker; the analyzer rejects incomplete runs by default. No resume-in-place is implemented.

## Experiment design

Each scene/parameter configuration has a unique pair ID. All compared methods share camera, geometry, material, opacity, lights, resolution and assets. Method order is deterministically shuffled within scene/repeat blocks. Depth-anchored kernels above 3 are not repeated. For non-stack geometries `layers=0` means the parameter is not applicable, not absence of transparency. Leaf geometry forces its leaf alpha field and therefore is tested only once in the spatial sweep.

| Experiment | Settings | Trials |
|---|---|---:|
| E1-depth | 1, 2, 4, 8, 16, 24 parallel surfaces; includes timed 24-peel baseline | 360 |
| E2-light | 1, 8, 16, 32, 64, 128, 256 lights; 24 layers | 385 |
| E3-resolution | 720p, 1080p, 1440p, 2160p; 24 layers | 220 |
| E4-opacity | .05, .15, .30, .50, .55, .70, .85, .95; 24 layers | 440 |
| E5-spatial | Panel, sphere, leaf, depth step, mixed, angled plates, stack; constant, gradient, leaf and high-frequency alpha; additional 24 intersecting plates and thin cards | 1595 |
| E5-camera | Five fixed yaw/pitch poses, angled plates | 275 |
| E5-background | Sponza on/off, angled plates; optional other models remain | 110 |
| E5-kernel | N=2,3,4,5,8 for weighted/binned, N=2,3 for anchored | 60 |
| E6-temporal | 32-frame static convergence, deterministic camera motion, deterministic object motion; 640x360 | 165 |
| E9-ablation | 3 opacities, 6 resolve variants; 24 layers | 90 |
| E7-memory | Automatic nominal texture accounting for every unique case | Included |
| E8-pipeline | 16 separate timestamp samples per stage per repeat | Included |
| E10-cross-GPU | Repeat suite unchanged on AMD/NVIDIA/Intel as available | External hardware |

E6 main GPU timings are measured with a fixed pose; the motion/convergence sequence is a separate **quality** experiment. It does not report dynamic-frame timing. Motion vectors/reprojection are intentionally absent in the frozen algorithm. Temporal history resets on camera/object motion, and the CSV records the actual history length. Each sequence frame has a matching depth-peeled reference; temporal residual RMSE is the change in signed image error from the preceding frame, not raw frame difference. Frame 0 has no prior frame and reports NaN.

### Methods

Main sweeps include v6 weighted, anchored, binned, existing WBOIT and 8-bin layered WBOIT, object-sorted forward, hybrid 2-peel + WBOIT, deferred screen-door and single-sample stochastic alpha, and each deferred dither with a simple 3x3 filter. Depth peeling is also timed in E1. Other original methods (fixed-order forward, raw forward screen-door, forward stochastic) remain interactive and in preview where appropriate. Temporal WPDT variants appear in E6.

The stochastic baseline uses independent per-pixel/per-surface hashing and nearest accepted fragments. It is a **single-sample, static stochastic alpha baseline**, not a reproduction of multisampled Stochastic Transparency. The hybrid baseline extracts two nearest depth layers, accumulates their exact front-to-back premultiplied color and opacity, and blends a WBOIT tail behind them. It is a practical hybrid implementation, not a verbatim reproduction of Maule et al. The deferred dither baselines use one G-buffer and one lighting pass, matching the central resource constraint of DA-WPDT. Their optional simple 3x3 spatial box filter is an intentionally basic comparison, not a state-of-the-art edge-aware reconstruction. Existing WBOIT/layered WBOIT implementations retain their v6 weight/partition choices; conclusions must identify these configurations rather than claim superiority over every possible implementation.

### Resolve-only ablations

The regular DA-WPDT shader is used for ablation 0; a separate shader implements other modes. Its mode 0 was numerically verified to match the original.

| ID | Change |
|---|---|
| 0 | Full frozen DA-WPDT |
| 1 | Only first anchor in composition; second and recovered anchors omitted |
| 2 | Two exact-ID anchors; no two additional recovered anchors |
| 3 | Residual opacity assigned the background color instead of residual estimate |
| 4 | Disable destination membership rejection in transparent gather |
| 5 | Disable opaque depth-plane slope compensation |

These isolate reconstruction choices. Capture, coverage, memory layout and depth-key generation are intentionally unchanged, so do not claim these variants measure the cost of eliminating anchor atomics or shared memory. A full single-anchor capture ablation and a no-shared-memory equivalent would require separate algorithm implementations and are not provided.

## Timing, quality and memory methodology

- Main elapsed GPU query includes all method-specific geometry, opaque and transparent rasterization, lighting, resolve and history, but excludes display, UI, readback, capture, CPU metrics and reference rendering. Synchronous query result retrieval is outside the GPU interval. These are GPU pipeline times, not end-to-end application FPS. Record hardware/driver, compiler options, GPU power/clock settings separately.
- Stage profiling uses separate timestamp trials, not instrumentation inside the main timed loop. Stage 0 opaque attributes, 1 coverage/depth anchors, 2 capture, 3 deferred lighting, 4 resolve/history. For forward/WBOIT/hybrid/peeling, stage 4 includes all transparent work (including transparent lighting and composition); it is not directly equivalent to WPDT resolve alone. Absent stages are omitted, not measured as zero.
- Reference: 24 front-to-back depth peels, with an additional 25th-layer occlusion-query probe outside timing. A positive probe marks the comparison invalid. The check cannot detect coincident depth fragments or fragments merged by the shader's depth epsilon; peeling also uses half-float accumulation, so this is a bounded numerical reference, not an arbitrary exact solution. Alpha <=0.001 is omitted by the reference. Depth ties, normal/material quantization and half-float precision are limitations.
- HDR linear RGB RMSE, relative RMSE, scene-peak PSNR, gradient RMSE, global luminance SSIM, ROI RMSE and edge RMSE. ROI is reference opacity >0.001. Edge band is within two pixels of an ROI change or opacity difference >0.1. Empty ROI/edge scores are NaN. Local SSIM uses 11x11 Gaussian (sigma 1.5), valid windows and fixed per-channel Reinhard x/(1+x) mapping followed by luminance. MS-SSIM uses 5 levels with standard weights and 2x2 average downsampling (valid-window implementation, negative mean CS clipped before fractional exponent). Both report full-image scores; local ROI SSIM is also available. This is a specified mapped-luminance variant, not HDR perceptual calibration.
- Alpha RMSE/MAE and coverage leakage/missing fractions are reported where the method exposes an alpha estimate. The stochastic/dither values are binary coverage or filtered coverage, not physical opacity. Forward methods without alpha metadata report NaN. Coverage fractions use all image pixels as denominator. Temporal metadata is current-frame coverage, not history-averaged opacity.
- Memory reports nominal active render-target bytes per pixel and full testbed allocated texture bytes based on formats/dimensions. Includes the testbed diagnostic outputs where used. It is not measured VRAM residency, allocator overhead, compression, shader scratch memory or asset memory. All testbed baseline buffers are allocated even when unused. On 4K the full target allocation can be substantial.
- Paired speedup = WBOIT median GPU ms / tested median GPU ms for same scene and repeat. Confidence intervals are 95% percentile bootstrap over the five paired repeat-level medians (descriptive, limited n); frames are not treated as independent experimental replicates. Do not infer universal superiority from an aggregate of unlike cases.

## Outputs

`plan.csv`, `manifest.txt`, `status.txt`, `timing_raw.csv`, `timing_summary.csv`, `quality.csv`, `pipeline_stages.csv`, `memory.csv`, `temporal.csv`, `captures/*.pfm` and `*.png` (selected static scenes). HDR PFM is authoritative for captures; PNG is for visual inspection. Reference HDR and reference opacity PFM are included for captured scenes. `hardware.txt` is generated by Windows runner. The analyzer creates `validation.txt`, `publication_cases.csv`, `experiment_summary.csv`, `stage_summary.csv`, `temporal_summary.csv`. `--allow-partial` is exploratory only. The optional plot script generates PNG and SVG scaling graphs. Supply the entire completed run directory (ZIP if convenient) to prepare the paper. Do not supply only aggregate screenshots; the raw measurements and manifest are needed.

## Verification status

```sh
cmake -S . -B out/cpu-tests -DGFX_ALPHA_TESTS_ONLY=ON -DCMAKE_BUILD_TYPE=Release
cmake --build out/cpu-tests
ctest --test-dir out/cpu-tests -V
python -m pip install numpy
python tests/publication_gl_test.py
```

Verified in this environment: standalone C++ math/plan/metrics tests, all six new shader program links in Mesa llvmpipe, ablation-mode-zero equivalence to original on actual 4- and 24-layer raster/resolve tests, finite ablation outputs with preserved alpha, hybrid composition shader and dither filter numerical checks, analysis tool on synthetic fixtures. The 32 original shader files are byte-identical to the v6 archive. Existing v4/v5/v6 software result files are retained as **historical** data, not v7 physical-GPU results. See `results/verification/v7_*` logs.

**Not verified here:** complete C++ GUI build and execution, new comparison pipelines end-to-end in Sponza, full benchmark on physical GPU, performance superiority, visual correctness of all new scene configurations. `gfx-research-base` is absent and network DNS access is unavailable in this environment. Full CMake configuration therefore failed; this is documented in `v7_full_cmake.txt`. Run Publication Preview on the target machine before collecting publication data. The release is a research testbed, not a claim of publication-ready empirical results.
