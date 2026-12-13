# gfx-research-alpha v5.0

Adaptive Weighted Pattern-Based Deferred Transparency (A-WPDT), an OpenGL 4.6 research prototype. It spatially multiplexes real transparent material data into one G-buffer, runs ordinary deferred lighting once per pixel, and reconstructs transparent color in HDR before tone mapping. This replaces v4's fixed global surface slots and blockwise resolve.

## Pipeline

1. Rasterize opaque attributes into the shared G-buffer (three RGBA16F attachments, D32F). Save opaque depth for background recovery.
2. Coverage/revealage prepass: depth-test every transparent surface against opaque depth with depth writes disabled. Two R32UI words record per-pixel surface membership; a third accumulates base-2 optical thickness `round(-log2(1-alpha)*4096)`. Alpha 1 uses a saturation sentinel. The threshold `alpha <= 0.001` is treated as empty. A surface ID is a single depth intersection; the test sphere has separate facing IDs. The representation supports IDs 1–63, while the UI stack supports 24. General meshes with multiple same-ID intersections need additional IDs or a different allocator.
3. Capture: choose an effective pattern size `min(user N, ceil(sqrt(localCount+1)))`. Rank active IDs by the membership bitset. Keep at least one opaque position in homogeneous regions; unused slots stay opaque. Rotate the chosen rank subset by a deterministic tile hash if local depth complexity exceeds N²−1. No draw call is dropped on kernel overflow. At silhouette pixels with an opaque-only four-neighbor, spare phases may be used for thin-feature rescue. This is a local approximation, not a proof of sampling every surface within every finite neighborhood.
4. Execute the existing full-rate deferred lighting pass unchanged; normal.a stores physical opacity and position.a stores surface ID + 1 (opaque = 1, empty = 0). The output HDR alpha carries opacity, not coverage.
5. Sliding resolve: per-destination membership rejects unrelated samples. Search radius is tied to actual local depth complexity rather than just the selected maximum kernel. The weighted variant interpolates spatial samples with opacity and approximate inverse sampling density. The visibility-weighted variant takes the nearest sample per ID, orders by recorded depth, and computes front-to-back contribution. Both retain total destination transmittance `T = exp2(-opticalThickness/4096)`. A missing color is estimated from sampled colors; in the ordered variant, residual opacity is assigned to an approximate rear tail. If no matching sample exists, the output falls back to the background and metadata records incomplete reconstruction. Uncovered pixels bypass reconstruction and retain exact original lighting. If background was overwritten, use nearby opaque samples weighted by distance and original opaque depth. The ordered resolve can terminate compositing when residual transmittance falls below 0.001 and actual total opacity exceeds 0.999.
6. Optional temporal modes rotate capture phases each frame and blend HDR results with up to 15 prior-frame equivalents (running mean until 16 frames, then EMA). This is **static-scene temporal supersampling**, not motion-vector reprojection or full TAA. History resets on view matrix, geometry, opacity, lighting, kernel, method, resolution or benchmark-case changes. No temporal history is required by the spatial modes.

## Methods

- Adaptive WPDT weighted: spatially interpolated alpha-weighted colors, order independent approximation.
- Adaptive WPDT weighted temporal: same plus phase rotation and history.
- Adaptive WPDT visibility weighted (default): depth-ordered, visibility-weighted colors with exact aggregate transmittance up to quantization.
- Adaptive WPDT visibility weighted temporal: same plus phase rotation and history.

N=1 is an opaque-only negative control; N=2..8 allows nominal local slot capacities 3, 8, 15, 24, 35, 48, 63. Overflow is represented across surrounding pixels and frames, rather than globally omitted. The kernel is a maximum allocation pattern size, not a hard limit on the sliding reconstruction footprint. The two resolve shaders are separately specialized at compile time. Baselines remain WBOIT, 8-bin layered WBOIT, fixed/sorted forward, screen-door, 24-layer depth peeling. Legacy v4 shaders and test are retained only for offline comparison.

## Cost and limitations

One material G-buffer and one lighting pass are retained. The auxiliary coverage/revealage texture costs 12 B/pixel; original opaque depth adds 4 B/pixel (reuses the existing testbed result depth). The HDR resolve is 8 B/pixel, temporal history another 8 B/pixel when enabled. The diagnostic RGBA16F target is testbed-only. The coverage prepass rerasterizes transparent geometry and uses two atomics per contributing fragment. Sliding reconstruction may increase texture traffic substantially, especially in high-depth-complexity regions; no GPU speedup is asserted. Background color cannot be recovered exactly where its sample was overwritten. Depth order, surface color and varying alpha are reconstructed from sparse samples. Coverage and total alpha are known per pixel, but cannot recover unseen layer colors. Weighted (unordered) mixing can be less accurate than v4 in some scenes; use visibility-weighted for best tested quality. Thin geometry rescue is heuristic. True opacity 1 intentionally blocks the surfaces behind it in the visibility-weighted mode; weighted unordered mode does not enforce that order. General transparency with refraction and arbitrary many intersections is outside the prototype.

## Build and run

CMake 3.25+, C++20, OpenGL 4.6, original pinned gfx-research-base dependency. The dependency is not bundled. If available locally:

```powershell
python -m pip install jinja2
cmake -S . -B out/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGFX_RESEARCH_BASE_LOCAL_PATH=../gfx-research-base
cmake --build out/build --parallel
ctest --test-dir out/build --output-on-failure
.\out\build\gfx-research-alpha.exe
```

Without a local checkout, omit `-DGFX_RESEARCH_BASE_LOCAL_PATH` to use the original CPM download. The GUI defaults to four layers, N=3, visibility-weighted mode. For an overflow stress case select N=2 and 12 or 24 layers. Tests tab: Smoke, Quick, Publication. Smoke includes 4 and 12 layers and kernels 1,2,3,4,8. Publication includes up to 24 planes, different alpha fields, light counts and geometry. Temporal cases receive warmup frames and start with empty history.

```powershell
.\out\build\gfx-research-alpha.exe --benchmark-pattern=smoke --benchmark-output=results/smoke
.\out\build\gfx-research-alpha.exe --benchmark-pattern=quick --benchmark-output=results/quick
.\out\build\gfx-research-alpha.exe --benchmark-pattern=paper --benchmark-output=results/paper
python tools/analyze_pattern.py results/paper
```

Use a new empty directory for each run. Benchmark timings cover all opaque, transparent, lighting, reconstruction and history work, excluding display, reference generation and capture. Reference is 24-depth peeling. Inspect individual cases before summarizing. `meta.r` = reconstructed aggregate opacity; `meta.g` = fraction of destination surface IDs represented in the current gather (0 if no coverage); `meta.b` = count/63. Temporal metadata describes the current frame, not accumulated history.

## Verification

`python tests/gl_compute_test.py` (Linux EGL, Mesa/llvmpipe, NumPy): actual rasterization of coverage and patterned G-buffer, actual compute reconstruction, all 19 application shader programs linked; 32 static raster/resolve combinations (1/4/12/24 planes × N=2/3/4/8 × weighted/ordered), four 16-frame temporal sequences, N=1 negative control, true opaque front surface, ID 63 and real deferred lighting smoke. RGB quantitative test uses identity lighting (albedo), so isolates reconstruction rather than a complete photometric scene. The 80×64 synthetic scene uses pixel-aligned solid-color planes, a one-pixel feature, and a background color/depth discontinuity. Exact reference is analytical ordered compositing. Legacy comparison uses analytically emulated old fixed-slot capture and the actual legacy edge resolve. No discrete GPU performance measurements are included. `results/verification/adaptive_scene.csv` and `adaptive_gl.txt` contain current outputs; `legacy_*` are v4 artifacts. `tests/reference_math.cpp` includes baseline arithmetic and optical-thickness quantization checks.

Full C++ application build still requires the unavailable gfx-research-base checkout. A headless GL smoke test is not a substitute for building and testing the Windows application.

## Related work

The approach should be compared to Pangerl, *Deferred Rendering Transparency* (ShaderX7, 2009), Kircher and Lawrance, *Inferred Lighting* (Sandbox 2009), Enderton et al., *Stochastic Transparency* (2011), McGuire and Bavoil, *Weighted Blended Order-Independent Transparency* (2013), and Friederichs et al., *Layered Weighted Blended Order-Independent Transparency* (2021). See the archived v4 README for bibliography links. Novelty is not established by this prototype; the research hypothesis is local coverage-aware sparse allocation plus separate revealage and sliding reconstruction with one ordinary lighting pass.
