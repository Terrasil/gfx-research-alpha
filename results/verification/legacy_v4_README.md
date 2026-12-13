# gfx-research-alpha

Weighted Pattern-Based Deferred Transparency (WPDT), an experimental OpenGL 4.6 testbed for fixed-slot, spatially multiplexed deferred transparency. Version 4.0 replaces the old sparse two-layer opacity estimator entirely.

## Method

The screen is partitioned into non-overlapping N×N tiles. Slot 0 is reserved for opaque geometry. Each transparent surface receives a stable slot from 1 to N²−1. The phase is `(x % N) + N * (y % N)`. Opacity is material opacity (1 minus transparency), not a stochastic coverage threshold. Opaque geometry first fills the ordinary G-buffer; a transparent fragment can overwrite its assigned phase only if it passes opaque depth testing. Closed spheres in the testbed consume two slots, one for each facing. Overflow surfaces are deliberately omitted, not merged or silently wrapped. This is a fixed global surface assignment, not a per-pixel depth-layer allocator. The interactive stack supports up to 24 planes; the slot representation supports up to 63 surfaces at N=8. The 24-peel reference limits the maximum tested depth complexity.

The G-buffer has three RGBA16F attachments (albedo/roughness, normal/opacity, position/validity) and one D32F depth attachment. Normal.a stores physical opacity for transparent samples and zero for opaque; position.a retains validity. One ordinary full-resolution deferred lighting dispatch shades the retained samples and copies opacity into HDR alpha. No separate transparent G-buffer or layer array is used. Each compute workgroup caches one or more complete tiles in shared memory. The no-mask resolve computes the transparent contribution once per tile and broadcasts it. Pixels that retained opaque data use their own background color; overwritten pixels use the reserved slot 0. No TAA or temporal history is required or implemented.

### Resolve variants

Let alpha_i be opacity, C_i the shaded linear RGB of layer i, C_bg the opaque color, and T=product(1-alpha_i).

- **WPDT weighted:** `C = T*C_bg + (1-T)*sum(alpha_i*C_i)/sum(alpha_i)`; if the sum is zero, return C_bg. Opacity alone determines relative color weight; the total background transmittance is the product rather than a normalized average. This is order independent for the represented samples, but approximate for multiple differently colored layers.
- **WPDT weighted + coverage mask:** same rule, but include a layer only if its bit is set at the destination pixel.
- **WPDT depth ordered:** sort the available samples by their recorded depth once per tile, then accumulate front to back: `C = sum(C_i*alpha_i*product_{j<i}(1-alpha_j)) + T*C_bg`. Exact for the available representative samples with stable local ordering, not exact per-pixel transparency in general.
- **WPDT depth ordered + coverage mask:** same sorted rule with per-pixel coverage filtering.

Optional coverage rasterization writes a bit per surface per pixel to one or two R32UI texture-array layers using atomic OR and early opaque depth tests with depth writes disabled. The subsequent capture has the same fixed pattern. This prevents a represented layer from contributing outside its rasterized visible footprint, but cannot recover a layer that missed its slot. It does not reconstruct full-resolution opacity variation, opaque color at overwritten pixels, or per-pixel order changes inside a tile.

## Cost model and limitations

| N | Transparent slots | Per-layer sample density |
|---:|---:|---:|
| 1 | 0 | 100% opaque |
| 2 | 3 | 25% |
| 3 | 8 | 11.11% |
| 4 | 15 | 6.25% |
| 5 | 24 | 4% |
| 6 | 35 | 2.78% |
| 7 | 48 | 2.04% |
| 8 | 63 | 1.56% |

At W×H pixels, at most W×H samples receive expensive lighting, irrespective of how many slots are occupied. This does not imply a corresponding end-to-end speedup: rasterization, quad execution, texture bandwidth, mask atomics, shared-memory resolve and lost background detail matter. The weighted unmasked resolve visits each tile's active slots once. The sorted modes also sort the samples (quadratic selection sort in the current prototype); masked modes revisit the active sample list per output pixel. Fixed slots can be reused by non-overlapping surfaces in a future allocator, but no such allocator is implemented here.

Format accounting: the shared base G-buffer is 28 B/pixel and HDR is 8 B/pixel. WPDT uses existing alpha channels, so no additional material attachment or layered buffer is required if those channels are available. An out-of-place HDR resolve requires 8 B/pixel (or reuse a suitable existing postprocess output). The mask costs an optional 4 B/pixel for N≤5 or 8 B/pixel for N≥6. The testbed also writes an 8 B/pixel diagnostic alpha target and allocates other comparison-only targets. These are not included in production-only accounting. Allocation sizes are analytical, not measured VRAM usage. A stencil-based capture, specialization by kernel, adaptive slot assignment, edge recovery, temporal reprojection and local-order refinement are follow-up hypotheses, not current features.

## Build

CMake 3.25+, C++20, Ninja, Python 3 with Jinja2, desktop OpenGL 4.6 core. The project still uses the original pinned `gfx-research-base` revision. The dependency is not included in this archive; initial configuration downloads it. If already checked out, use `-DGFX_RESEARCH_BASE_LOCAL_PATH=../gfx-research-base`.

```powershell
python -m pip install jinja2
cmake -S . -B out/build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build out/build --parallel
ctest --test-dir out/build --output-on-failure
.\out\build\gfx-research-alpha.exe
```

The default scene is a four-plane stack and N=3. Choose methods, kernel 1–8, alpha, geometry, light count and camera in the GUI. Choose `Smoke test`, `Quick test` or `Publication test` in Tests.

## Reproducible experiments

```powershell
.\out\build\gfx-research-alpha.exe --benchmark-pattern=smoke --benchmark-output=results/smoke
.\out\build\gfx-research-alpha.exe --benchmark-pattern=quick --benchmark-output=results/quick
.\out\build\gfx-research-alpha.exe --benchmark-pattern=paper --benchmark-output=results/paper
python tools/analyze_pattern.py results/paper
```

Use a new empty directory for each run. All methods use the original shared test scene, material alpha and lighting model. Baselines: weighted blended OIT, layered weighted OIT (8 bins), fixed-order and object-sorted forward alpha, screen-door transparency and 24-layer depth peeling. Unlike the old study, the timer covers opaque rasterization, transparent processing, lighting and resolve for every method, excluding display, reference generation, and capture. GPU timings use GL_TIME_ELAPSED with a blocking result read; warm-up frames are discarded, then all samples are recorded. The paper profile uses 1280×720, light counts 8/64, multiple opacities, geometry families and constant/gradient alpha. It includes capacity overflow cases intentionally; distinguish them from cases in which all surfaces have a slot. The smoke profile uses a 320×240 stack of three planes and includes the N=1 negative control.

Outputs: `timing_raw.csv`, `timing_summary.csv`, `quality.csv`, `manifest.txt`, and selected HDR PFM and PNG captures. Alpha reference is the accumulated opacity of depth peeling, not approximate forward object sorting. Quality includes RGB RMSE, relative RMSE, PSNR, global luminance SSIM, gradient RMSE, alpha RMSE/MAE, false-positive and false-negative fractions over all image pixels. `analyze_pattern.py` pairs methods with WBOIT in the same scene/repeat and reports median ratios; no universal speedup is assumed. The paper profile is intentionally extensive; run smoke first.

## Verification included in this archive

- `tests/reference_math.cpp`: standalone C++20 arithmetic/slot tests passed.
- `tests/gl_compute_test.py`: actual GLSL program compilation and link, plus 32 randomized resolve cases (N=1–8 × four methods) tested against independent CPU math, including partial tiles and two-word masks. Run under Linux EGL/Mesa with NumPy. The verification environment was llvmpipe software rendering, not a discrete GPU. Mesa version overrides were used to expose GLSL 460.
- A small synthetic 127×95 scene (three alpha layers, changing opacity, shapes and checkerboard background) exercised the real resolve shader with analytically generated G-buffer samples and masks. `results/verification/synthetic_scene.csv` reports image errors. It is not a full scene rendering or GPU speed benchmark.
- Full application configuration was attempted and blocked by inability to resolve the CPM download host; see `results/verification/cmake_configure.txt`. C++ integration and hardware performance remain unverified. No measured GPU speedup is claimed.

## Related work and publication hypothesis

1. D. Pangerl. *Deferred Rendering Transparency*. ShaderX7, 2009, pp. 217–224. Prior stippled deferred transparency.
2. S. Kircher and A. Lawrance. *Inferred Lighting: Fast Dynamic Lighting and Shadows for Opaque and Translucent Objects*. Sandbox 2009, pp. 39–45. Interleaved opaque/translucent lighting and discontinuity-sensitive filtering. [Technical discussion and prototype](https://therealmjp.github.io/posts/inferred-rendering/).
3. M. McGuire and L. Bavoil. [Weighted Blended Order-Independent Transparency](https://jcgt.org/published/0002/02/09/). JCGT, 2013.
4. F. Friederichs, M. Eisemann and E. Eisemann. [Layered Weighted Blended Order-Independent Transparency](https://publications.graphics.tudelft.nl/papers/88). Graphics Interface, 2021.
5. E. Enderton et al. [Stochastic Transparency](https://research.nvidia.com/publication/2011-08_stochastic-transparency). IEEE TVCG, 2011.
6. A. Schollmeyer et al. [Order-Independent Transparency for Programmable Deferred Shading Pipelines](https://diglib.eg.org/items/37a0163d-912c-4894-a799-d25d0e872148). 2015.
7. T. Porter and T. Duff. [Compositing Digital Images](https://doi.org/10.1145/800031.808606). SIGGRAPH, 1984.

Spatial interleaving and weighted blending are prior art. A credible paper must isolate what the particular single-G-buffer, shared-tile compute implementation, variable capacity, and coverage-mask ablation offer on modern GPUs. Compare against the closest stippled/inferred transparency baseline (not yet implemented as a faithful reimplementation) as well as WBOIT and depth peeling. Report quality/time/VRAM trade-offs, failures on thin silhouettes, depth intersections, and temporal camera motion. No novelty or publication acceptance is claimed merely from combining known components.
