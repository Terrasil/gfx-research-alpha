# gfx-research-alpha v6.0

Weighted Pattern-Based Deferred Transparency research, OpenGL 4.6 / C++20. All proposed modes write sparse real transparent material data into the **same opaque G-buffer**, run one ordinary full-rate deferred lighting pass, and reconstruct a continuous HDR transparency image afterward. No transparent material is shaded in a separate forward pass. v6 replaces the slow v5 per-pixel full layer sort with bounded depth selection and shared-memory reconstruction.

## Proposed modes

| Mode | Capture | Resolve | Intended use |
|---|---|---|---|
| Adaptive WPDT weighted | Uniform spatial allocation, rotating coprime rank stride on overflow | Sliding nearest available sample per distinct surface ID, alpha-weighted color, exact aggregate transmittance | Fast unordered approximation |
| Depth-anchored WPDT (default) | Adaptive 2x2/3x3 patterns with two depth-priority anchors and a sampled residual | Two exact local depth identities, up to two additional approximate nearest layers, visibility-weighted residual | Medium/high opacity and overlapping or intersecting surfaces |
| Depth-binned WPDT | Same capture as weighted | Eight approximate depth strata, blended front-to-back, no full sort | Lower individual opacity, where many layers contribute visibly |

Each mode also has a separate temporal variant, accumulating HDR results with rotating capture phases. History resets on view/material/configuration changes, so this is static-scene temporal supersampling, not motion-vector reprojection. Spatial variants do not require history. N=1 is an opaque-only negative control. Weighted/binned support N=2..8. Anchored deliberately caps the effective micro-pattern at N=3 to avoid large block artifacts and keep the sliding gather bounded; N=4..8 produce the same effective capture and resolve as N=3. The displayed nominal capacity N²−1 is not a global object limit, or a guarantee of all colors being represented locally.

## Shared pipeline

1. Render opaque attributes into the existing three RGBA16F G-buffer attachments and D32F depth. Preserve original opaque depth for reconstruction.
2. Coverage/revealage prepass depth-tests all transparent surfaces against opaque depth with depth writes disabled. Two R32UI words record per-pixel surface membership; a third accumulates base-2 optical thickness `round(-log2(1-alpha)*4096)`. Alpha 1 uses a saturation sentinel. The threshold `alpha <= 0.001` is treated as empty. This preserves aggregate target transmittance `T = exp2(-opticalThickness/4096)` up to quantization.
3. Capture transparent material attributes into selected G-buffer texels. No draw call is removed for kernel overflow. For weighted/binned, active IDs are ranked via `bitCount(bits below this ID)` rather than iterating the bitset. Rotating coprime rank stride distributes overflow more evenly. Unused phases retain opaque material samples. For anchored capture, local depth keys and a small scrambled role pattern preserve priority layers. A thin-front silhouette rescue may spend otherwise reserved samples. `normal.a` is physical opacity. `position.a` is surface ID + 1 in weighted/binned or surface ID + 1 + 64 × role in anchored. All values are exactly representable in RGBA16F. Opaque = 1, empty = 0.
4. Execute the existing deferred lighting pass unchanged. The output HDR alpha carries physical opacity, not coverage.
5. Resolve in shared 8x8 workgroups with a sliding halo cache. Each target is filtered by its full-resolution membership mask, so unrelated transparent samples do not spread outside its silhouette. Pixels with no transparent coverage bypass reconstruction. Reconstruct background only where its original sample was overwritten and its transmittance is relevant. Use a slope-limited local opaque-depth plane to reject background samples across sharp discontinuities. These are approximate spatial interpolations, not full-resolution background lighting.
6. Optional temporal modes use a running mean through 16 frames, then EMA. Reset on view, geometry, opacity, lighting, kernel, method, resolution or benchmark-case changes.

## Depth-anchored resolve

The coverage pass adds two R32UI planes containing the two largest distinct reversed 24-bit depth + 6-bit surface-ID keys. One `imageAtomicMax` returns the previous largest key; the smaller of the previous and incoming key is a candidate for the second largest, reduced by a second `imageAtomicMax`. The result is independent of draw order for distinct keys. No full per-layer depth storage is required. The exact local anchor IDs are used to pick corresponding G-buffer samples. Two additional approximate nearest IDs are obtained from the sampled depth buffer in the sliding gather, with four scalar candidates instead of arrays indexed by layer ID. Nearby depth samples can disagree at intersections; the first two anchors are exact identities at the target, not exact colors/alphas.

On overflow, residual capture uses independent per-surface stochastic alpha acceptance plus ordinary depth testing. If capacity suffices, remaining IDs are assigned deterministic phases. The resolved weights for reconstructed anchors are `w0 = a0`, `w1 = (1-a0)*a1`, `w2 = (1-a0)*(1-a1)*a2`, etc., capped by the actual aggregate opacity. `C = sum(wi*Ci) + residualOpacity * residualColor + T * background`. Residual color is approximate; it can include samples already used for an approximate anchor. This method intentionally prioritizes front contributions instead of allocating equally to nearly invisible distant surfaces. For example, four layers of alpha 0.55 leave 0.45^4 = 4.10% transmittance. At 24 such layers, physical background transmittance is only ~4.75e-9; no artificial visibility floor is imposed. All surfaces still participate in the aggregate transmittance even when their individual colors are not captured.

## Depth-binned resolve

The shared halo provides local sampled minimum and maximum depth. Eight depth bins use finer spacing near the front (`sqrt(normalizedDepth)`); each unique sampled ID contributes once. Within a bin the color is alpha weighted and the bin transmittance is the product of `(1-alpha)` for its represented surfaces. The bins are composited front-to-back; the resulting opacity is normalized to the exact target aggregate opacity. This is an approximate layered compositing technique, not exact sorting. It does not need the extra depth-key planes of the anchored variant. Its quality is better than anchored in the tested low-alpha case, at greater resolve cost than the new weighted variant.

## Cost and known limitations

- One material G-buffer and one lighting pass are retained. The auxiliary coverage/revealage texture costs 12 B/pixel in weighted/binned and 20 B/pixel in anchored. Original opaque depth adds 4 B/pixel (reuses the existing testbed result depth). The HDR resolve is 8 B/pixel; temporal history is another 8 B/pixel when enabled. The diagnostic RGBA16F target is testbed-only.
- Coverage rerasterizes transparent geometry and uses two atomics per contributing fragment, plus up to two extra depth-key atomics in anchored. This can be significant at high overdraw. No physical GPU speedup is asserted without full pipeline measurements.
- Anchored sliding footprint is at most 7x7, compared with v5's 9x9 in the 24-layer, N=3 case. Shared cache removes redundant texture fetches between adjacent destinations. Weighted/binned use up to 17x17 on extreme depth complexity, with a workgroup-adaptive shared halo and early completion for already represented IDs.
- No exact per-pixel original background color exists where overwritten. Coverage prevents unrelated transparency leaking outside the silhouette, but sparse reconstruction can still miss subpixel geometry, textures, depth crossings, and varying per-layer alpha. A nearest sample in Chebyshev rings is not necessarily the nearest in Euclidean distance. The visibility variant is less accurate for low individual alpha with many layers; use binned in this case. All objects are drawn, but not all individual colors are guaranteed to appear in every frame or neighborhood.
- The coverage representation supports IDs 1–63, UI stack up to 24 planes. A surface ID is a single depth intersection; the test sphere has separate facing IDs. General meshes with multiple same-ID intersections require additional IDs or a different allocator. Distinct depth keys use 24-bit normalized depth; extremely close depths may tie. True alpha 1 intentionally occludes rear colors in the visibility variant. Refraction and arbitrary many intersections are outside this prototype.

## Build and run

CMake 3.25+, C++20, OpenGL 4.6. The original pinned gfx-research-base dependency is not bundled. If available locally:

```powershell
python -m pip install jinja2
cmake -S . -B out/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGFX_RESEARCH_BASE_LOCAL_PATH=../gfx-research-base
cmake --build out/build --parallel
ctest --test-dir out/build --output-on-failure
.\out\build\gfx-research-alpha.exe
```

Without a local checkout, omit the local-path option to use the original CPM download. GUI defaults to anchored, N=3, four layers. The Method tab contains optional `Profile GPU passes` for opaque, coverage, capture, lighting, and resolve/history timestamp timings. This opt-in profiling is disabled during benchmark runs. When changing a method allow pending GPU query results to settle. The Tests tab contains Smoke, Quick, Publication, and `Stress: 24 layers / 256 lights` (1600x900, N=2/3, alpha 0.55/0.15, three repeats, 32 warmup and 60 measured samples). Stress resets to the default camera; the exact interactive screenshot camera is not reproduced.

```powershell
.\out\build\gfx-research-alpha.exe --benchmark-pattern=stress --benchmark-output=results/stress-v6
python tools/analyze_pattern.py results/stress-v6
```

Use a new empty directory for each run. Benchmark timings cover all opaque, transparent, lighting, reconstruction and history work, excluding display, reference generation and capture export. Reference is 24-depth peeling. Inspect individual cases before summarizing. `meta.r` = reconstructed aggregate opacity; `meta.g` = fraction of destination surface IDs represented in the current gather; `meta.b` = count/63. Temporal metadata describes the current frame, not accumulated history. Baseline WBOIT, 8-bin layered WBOIT, fixed/sorted forward, screen-door and depth peeling are unchanged. v4 and v5 shaders/tests are included for offline comparison, not GUI methods.

## Verification

`tests/reference_math.cpp` independently checks compositing, masks, optical thickness, top-two key reductions over 1000 randomized permutations and the coprime stride. `tests/gl_compute_test.py` performs actual headless OpenGL shader compilation/linking, rasterization, coverage, G-buffer capture, compute resolve, analytic RGB/alpha comparisons, thin-silhouette and opaque-front tests, 24-layer tilted planes, depth-key identity verification and a 256-light deferred smoke test. Quality tests use identity lighting to isolate reconstruction; the lighting smoke checks finite outputs, not quality against full shaded Sponza. The optional software timings measure median of seven dispatch+glFinish wall-time samples after two warmup dispatches, 320x240, on Mesa llvmpipe. They measure only resolve, not the actual GPU or the full application. They are not hardware FPS predictions.

```sh
python -m pip install numpy
python tests/gl_compute_test.py
g++ -std=c++20 -O3 tests/reference_math.cpp -o reference_math && ./reference_math
```

See `results/verification/v6_gl_test.txt`, `stress_scene.csv`, `depth_anchored_scene.csv`, `software_resolve.csv`, `v6_reference_math.txt`. Prior v5 results in `adaptive_scene.csv` are retained. The full application was not compiled in the verification environment because the local gfx-research-base dependency is missing; see `v6_cmake_configure.txt`.
