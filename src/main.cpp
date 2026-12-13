#include "experiment_gpu_timer.hpp"
#include "publication_plan.hpp"
#include "publication_metrics.hpp"
#include "overdraw_preview.hpp"
#include "gallery_mesh.hpp"

#include <chrono>
#include <bit>
#include <functional>
#include <type_traits>
#include <stdexcept>
#include <gfx/alpha/layered_wboit_target.hpp>
#include <gfx/alpha/textured_obj_scene.hpp>
#include <gfx/alpha/wboit_target.hpp>

#include <gfx/research/application.hpp>
#include <gfx/research/assets.hpp>
#include <gfx/research/framebuffer.hpp>
#include <gfx/research/fullscreen_triangle.hpp>
#include <gfx/research/gpu_timer.hpp>
#include <gfx/research/model.hpp>
#include <gfx/research/orbit_camera.hpp>
#include <gfx/research/primitives.hpp>
#include <gfx/research/screenshot.hpp>
#include <gfx/research/shader.hpp>
#include <gfx/research/texture_2d.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <glad/gl.h>
#include <GLFW/glfw3.h>
#include <imgui.h>
#include <glm/ext/matrix_clip_space.hpp>
#include <glm/ext/matrix_transform.hpp>
#include <glm/geometric.hpp>
#include <glm/mat4x4.hpp>
#include <glm/vec2.hpp>
#include <glm/vec3.hpp>
#include <glm/vec4.hpp>
namespace {
    enum Method { METHOD_PATTERN_WEIGHTED, METHOD_PATTERN_WEIGHTED_EDGE, METHOD_PATTERN_SORTED, METHOD_PATTERN_SORTED_EDGE, METHOD_PATTERN_BINNED, METHOD_PATTERN_BINNED_TEMPORAL,
        METHOD_WBOIT, METHOD_LAYERED_WBOIT, METHOD_CLASSIC_FORWARD_ALPHA, METHOD_SORTED_FORWARD_ALPHA,
        METHOD_RAW_DITHER, METHOD_DEPTH_PEEL_REFERENCE, METHOD_STOCHASTIC_SINGLE, METHOD_HYBRID_TWO, METHOD_DEFERRED_SCREEN, METHOD_DEFERRED_STOCHASTIC, METHOD_DEFERRED_SCREEN_FILTER, METHOD_DEFERRED_STOCHASTIC_FILTER };
    static_assert(METHOD_PATTERN_SORTED==2 && METHOD_DEPTH_PEEL_REFERENCE==11 && METHOD_STOCHASTIC_SINGLE==12 && METHOD_HYBRID_TWO==13);
    constexpr std::array<const char*, 18> METHOD_LABELS = {"Adaptive WPDT weighted", "Adaptive WPDT weighted temporal", "Depth-anchored WPDT", "Depth-anchored WPDT temporal", "Depth-binned WPDT", "Depth-binned WPDT temporal", "Weighted blended OIT", "Layered weighted OIT (8 bins)", "Fixed-order forward", "Object-sorted forward", "Screen-door transparency", "Depth peeling reference (24/64)", "Stochastic transparency (1 sample)", "Hybrid 2 peels + WBOIT", "Deferred screen-door", "Deferred stochastic (1 sample)", "Deferred screen-door + 3x3 filter", "Deferred stochastic + 3x3 filter"};
    constexpr std::array<const char*, 18> METHOD_IDS = {"awpdt-weighted", "awpdt-weighted-temporal", "dawpdt", "dawpdt-temporal", "dbwpdt", "dbwpdt-temporal", "wboit", "layered-wboit-8", "forward-fixed", "forward-sorted", "raw-dither", "depth-peel-24", "stochastic-single", "hybrid-2-wboit", "deferred-screen", "deferred-stochastic", "deferred-screen-filter", "deferred-stochastic-filter"};
    constexpr int MAX_TRANSPARENT_LAYERS = 24;
    constexpr int REFERENCE_PEEL_LAYERS = 24;
    bool patternMethod(int m) { return m >= 0 && m <= METHOD_PATTERN_BINNED_TEMPORAL; }
    bool anchoredMethod(int m) { return m==METHOD_PATTERN_SORTED || m==METHOD_PATTERN_SORTED_EDGE; }
    bool binnedMethod(int m) { return m==METHOD_PATTERN_BINNED || m==METHOD_PATTERN_BINNED_TEMPORAL; }
    bool deferredDither(int m){return m>=METHOD_DEFERRED_SCREEN&&m<=METHOD_DEFERRED_STOCHASTIC_FILTER;}
    bool rawDeferredDither(int m){return m==METHOD_DEFERRED_SCREEN||m==METHOD_DEFERRED_STOCHASTIC;}
    bool temporalMethod(int m) { return patternMethod(m) && (m & 1); }

    constexpr std::array<const char*, 5> ALPHA_MODE_LABELS = {
        "Constant",
        "Horizontal gradient",
        "Leaf-like cutout",
        "High-frequency field", "Soft smoke field"
    };

    constexpr std::array<const char*, 5> ALPHA_MODE_IDS = {
        "constant",
        "gradient",
        "leaf",
        "high-frequency", "soft-smoke"
    };

    constexpr std::array<const char*, 18> TRANSPARENT_GEOMETRY_LABELS = {
        "Glass panel",
        "Sphere",
        "Leaf card",
        "Depth step",
        "Mixed scene",
        "Angled plates",
        "Layer stack",
        "Intersecting stack",
        "Thin card stack",
        "Intersecting spheres", "Intersecting dragon / Suzanne / teapot", "Rabbit and glass spheres",
        "Smoke-like translucent cards", "Dense foliage", "Mixed meshes and smoke", "Parallel sorting validation",
        "Gallery / Glass iris", "Gallery / Mountain relief"
    };

    constexpr std::array<const char*, 18> TRANSPARENT_GEOMETRY_IDS = {
        "panel",
        "sphere",
        "leaf-card",
        "depth-step",
        "mixed",
        "angled-plates",
        "layer-stack",
        "intersecting-stack",
        "thin-card-stack",
        "intersecting-spheres", "intersecting-models", "rabbit-spheres",
        "smoke-cards", "dense-foliage", "models-smoke", "parallel-validation", "glass-iris", "mountain-relief"
    };

    constexpr glm::vec3 SPONZA_GROUND_POSITION = {0.0f, 0.0f, 0.0f};
    constexpr float SPONZA_TARGET_SIZE = 14.0f;
    constexpr float SPONZA_YAW_RADIANS = 0.0f;

    // Orbit around the visual center of Sponza. The default position matches the
    // useful interior view near (3.75, 1.09, 0.12) while always looking inward.
    constexpr glm::vec3 SPONZA_ORBIT_CENTER = {0.0f, 1.35f, 0.0f};
    constexpr float DEFAULT_CAMERA_DISTANCE = 4.05f;
    constexpr float DEFAULT_CAMERA_YAW = 1.54f;
    constexpr float DEFAULT_CAMERA_PITCH = -0.06f;
    constexpr float DEFAULT_CAMERA_FOV = 54.0f;
    constexpr float DEFAULT_CAMERA_NEAR = 0.03f;
    constexpr float DEFAULT_CAMERA_FAR = 250.0f;
    constexpr float CAMERA_MOUSE_SENSITIVITY = 0.0022f;
    constexpr float CAMERA_KEY_ORBIT_SPEED = 0.95f;
    constexpr float CAMERA_KEY_ZOOM_SPEED = 2.2f;
    constexpr float CAMERA_FAST_MULTIPLIER = 3.5f;
    constexpr float CAMERA_MIN_DISTANCE = 1.25f;
    constexpr float CAMERA_MAX_DISTANCE = 7.0f;

    struct LaunchOptions {
        std::string profile;
        std::filesystem::path benchmarkOutput = "results/benchmark";
        std::string experimentFilter;
        int galleryWidth=0;
        bool nullContext=false;
        std::filesystem::path galleryRoot="results/gallery";
    };
    struct BenchmarkCase {
        std::string pairId;
        int method, kernel, geometry, layers, alphaMode, lights, width, height, repeat, warmup, samples;
        float alpha;
        bool capture;
        std::string experiment="legacy";
        int camera=0,sequence=0,ablation=0;
        bool sponza=true;
        int ao=0;
    };
    struct TimingStats {
        double mean = 0.0;
        double median = 0.0;
        double stddev = 0.0;
        double p95 = 0.0;
        double minimum = 0.0;
        double maximum = 0.0;
    };

    struct ImageMetrics {
        double rmse = 0.0;
        double relativeRmse = 0.0;
        double psnr = 0.0;
        double maximumAbsolute = 0.0;
        double gradientRmse = 0.0;
        double gradientRelativeRmse = 0.0;
        double gradientTransfer = 1.0;
        double globalSsim = 1.0;
        double orderedPhaseResidualRatio = 0.0;
    };

    glm::mat4 fittedModelTransform(
        const gfx::research::Model& model,
        const glm::vec3& groundPosition,
        const float targetSize,
        const float yawRadians
    ) {
        const glm::vec3 minimum = model.bounds_min();
        const glm::vec3 maximum = model.bounds_max();
        const glm::vec3 extent = maximum - minimum;
        const float largestExtent = std::max({extent.x, extent.y, extent.z, 1e-5f});
        const float scale = targetSize / largestExtent;
        const glm::vec3 anchor(
            (minimum.x + maximum.x) * 0.5f,
            minimum.y,
            (minimum.z + maximum.z) * 0.5f
        );

        glm::mat4 transform(1.0f);
        transform = glm::translate(transform, groundPosition);
        transform = glm::rotate(transform, yawRadians, glm::vec3(0.0f, 1.0f, 0.0f));
        transform = glm::scale(transform, glm::vec3(scale));
        transform = glm::translate(transform, -anchor);
        return transform;
    }

    glm::mat4 fittedSceneTransform(
        const gfx::alpha::TexturedObjScene& scene,
        const glm::vec3& groundPosition,
        const float targetSize,
        const float yawRadians
    ) {
        const glm::vec3 minimum = scene.bounds_min();
        const glm::vec3 maximum = scene.bounds_max();
        const glm::vec3 extent = maximum - minimum;
        const float largestExtent = std::max({extent.x, extent.y, extent.z, 1e-5f});
        const float scale = targetSize / largestExtent;
        const glm::vec3 anchor(
            (minimum.x + maximum.x) * 0.5f,
            minimum.y,
            (minimum.z + maximum.z) * 0.5f
        );

        glm::mat4 transform(1.0f);
        transform = glm::translate(transform, groundPosition);
        transform = glm::rotate(transform, yawRadians, glm::vec3(0.0f, 1.0f, 0.0f));
        transform = glm::scale(transform, glm::vec3(scale));
        transform = glm::translate(transform, -anchor);
        return transform;
    }

    std::string scalarToken(const float value) {
        std::ostringstream stream;
        stream << std::fixed << std::setprecision(3) << value;
        std::string result = stream.str();
        std::replace(result.begin(), result.end(), '-', 'm');
        std::replace(result.begin(), result.end(), '.', 'p');
        return result;
    }

    const char* glString(const GLenum name) {
        const auto* value = glGetString(name);
        return value ? reinterpret_cast<const char*>(value) : "unknown";
    }

    TimingStats calculateStats(const std::vector<double>& values) {
        TimingStats result;
        if (values.empty()) return result;
        std::vector<double> sorted = values;
        std::sort(sorted.begin(), sorted.end());
        result.minimum = sorted.front();
        result.maximum = sorted.back();
        result.mean = std::accumulate(sorted.begin(), sorted.end(), 0.0) / static_cast<double>(sorted.size());
        const std::size_t middle = sorted.size() / 2;
        result.median = sorted.size() % 2 == 0 ? (sorted[middle - 1] + sorted[middle]) * 0.5 : sorted[middle];
        double variance = 0.0;
        for (const double value : sorted) {
            const double d = value - result.mean;
            variance += d * d;
        }
        variance /= static_cast<double>(sorted.size());
        result.stddev = std::sqrt(variance);
        const std::size_t p95Index = std::min(
            sorted.size() - 1,
            static_cast<std::size_t>(std::ceil(static_cast<double>(sorted.size()) * 0.95)) - 1
        );
        result.p95 = sorted[p95Index];
        return result;
    }

    std::vector<float> readTextureRgba(const unsigned int texture, const int width, const int height) {
        std::vector<float> rgba(static_cast<std::size_t>(width) * height * 4);
        glGetTextureImage(texture, 0, GL_RGBA, GL_FLOAT, static_cast<GLsizei>(rgba.size() * sizeof(float)), rgba.data());
        return rgba;
    }

    bool saveTexturePfm(const std::filesystem::path& path, const unsigned int texture, const int width, const int height) {
        if (!texture || width <= 0 || height <= 0) return false;
        if (path.has_parent_path()) std::filesystem::create_directories(path.parent_path());
        const std::vector<float> rgba = readTextureRgba(texture, width, height);
        std::ofstream stream(path, std::ios::binary | std::ios::trunc);
        if (!stream) return false;
        stream << "PF\n" << width << ' ' << height << "\n-1.0\n";
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                const std::size_t index = (static_cast<std::size_t>(y) * width + x) * 4;
                stream.write(reinterpret_cast<const char*>(&rgba[index]), sizeof(float) * 3);
            }
        }
        return stream.good();
    }

    bool saveTextureChannelPfm(
        const std::filesystem::path& path,
        const unsigned int texture,
        const int width,
        const int height,
        const int channel
    ) {
        if (!texture || width <= 0 || height <= 0 || channel < 0 || channel > 3) return false;
        if (path.has_parent_path()) std::filesystem::create_directories(path.parent_path());
        const std::vector<float> rgba = readTextureRgba(texture, width, height);
        std::ofstream stream(path, std::ios::binary | std::ios::trunc);
        if (!stream) return false;
        stream << "Pf\n" << width << ' ' << height << "\n-1.0\n";
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                const std::size_t index = (static_cast<std::size_t>(y) * width + x) * 4 + static_cast<std::size_t>(channel);
                stream.write(reinterpret_cast<const char*>(&rgba[index]), sizeof(float));
            }
        }
        return stream.good();
    }

    ImageMetrics calculateImageMetrics(const std::vector<float>& image, const std::vector<float>& reference) {
        ImageMetrics result;
        if (image.size() != reference.size() || image.empty()) {
            result.rmse = result.relativeRmse = result.psnr = result.maximumAbsolute = std::numeric_limits<double>::quiet_NaN();
            result.gradientRmse = result.gradientRelativeRmse = result.gradientTransfer = std::numeric_limits<double>::quiet_NaN();
            result.globalSsim = result.orderedPhaseResidualRatio = std::numeric_limits<double>::quiet_NaN();
            return result;
        }

        long double squaredError = 0.0;
        long double squaredReference = 0.0;
        double peak = 1e-12;
        double maximumAbsolute = 0.0;
        std::size_t channels = 0;
        for (std::size_t i = 0; i + 3 < image.size(); i += 4) {
            for (int c = 0; c < 3; ++c) {
                const double a = image[i + static_cast<std::size_t>(c)];
                const double b = reference[i + static_cast<std::size_t>(c)];
                const double d = a - b;
                squaredError += d * d;
                squaredReference += b * b;
                peak = std::max(peak, std::abs(b));
                maximumAbsolute = std::max(maximumAbsolute, std::abs(d));
                ++channels;
            }
        }
        const double mse = static_cast<double>(squaredError / std::max<std::size_t>(channels, 1));
        const double refMse = static_cast<double>(squaredReference / std::max<std::size_t>(channels, 1));
        result.rmse = std::sqrt(mse);
        result.relativeRmse = result.rmse / std::max(std::sqrt(refMse), 1e-12);
        result.psnr = mse <= 0.0 ? std::numeric_limits<double>::infinity() : 10.0 * std::log10((peak * peak) / mse);
        result.maximumAbsolute = maximumAbsolute;
        return result;
    }

    void calculateGradientMetrics(const std::vector<float>& image, const std::vector<float>& reference, const int width, const int height, ImageMetrics& result) {
        if (image.size() != reference.size() || width < 2 || height < 2) {
            result.gradientRmse = result.gradientRelativeRmse = result.gradientTransfer = std::numeric_limits<double>::quiet_NaN();
            return;
        }
        long double squaredError = 0.0;
        long double squaredReference = 0.0;
        std::size_t values = 0;
        const auto sample = [&](const std::vector<float>& data, const int x, const int y, const int c) {
            return static_cast<double>(data[(static_cast<std::size_t>(y) * width + x) * 4 + c]);
        };
        for (int y = 0; y < height - 1; ++y) {
            for (int x = 0; x < width - 1; ++x) {
                for (int c = 0; c < 3; ++c) {
                    const double ax = sample(image, x + 1, y, c) - sample(image, x, y, c);
                    const double ay = sample(image, x, y + 1, c) - sample(image, x, y, c);
                    const double rx = sample(reference, x + 1, y, c) - sample(reference, x, y, c);
                    const double ry = sample(reference, x, y + 1, c) - sample(reference, x, y, c);
                    const double dx = ax - rx;
                    const double dy = ay - ry;
                    squaredError += dx * dx + dy * dy;
                    squaredReference += rx * rx + ry * ry;
                    values += 2;
                }
            }
        }
        const double mse = static_cast<double>(squaredError / std::max<std::size_t>(values, 1));
        const double refMse = static_cast<double>(squaredReference / std::max<std::size_t>(values, 1));
        result.gradientRmse = std::sqrt(mse);
        result.gradientRelativeRmse = result.gradientRmse / std::max(std::sqrt(refMse), 1e-12);

        long double methodGradientEnergy = 0.0;
        for (int y = 0; y < height - 1; ++y) {
            for (int x = 0; x < width - 1; ++x) {
                for (int c = 0; c < 3; ++c) {
                    const double ax = sample(image, x + 1, y, c) - sample(image, x, y, c);
                    const double ay = sample(image, x, y + 1, c) - sample(image, x, y, c);
                    methodGradientEnergy += ax * ax + ay * ay;
                }
            }
        }
        result.gradientTransfer = std::sqrt(static_cast<double>(methodGradientEnergy / std::max(squaredReference, 1e-24L)));
    }

    double calculateGlobalLuminanceSsim(const std::vector<float>& image, const std::vector<float>& reference) {
        if (image.size() != reference.size() || image.empty()) return std::numeric_limits<double>::quiet_NaN();
        long double meanA = 0.0;
        long double meanB = 0.0;
        double peak = 1e-6;
        std::size_t samples = 0;
        for (std::size_t i = 0; i + 3 < image.size(); i += 4) {
            const double a = 0.2126 * image[i] + 0.7152 * image[i + 1] + 0.0722 * image[i + 2];
            const double b = 0.2126 * reference[i] + 0.7152 * reference[i + 1] + 0.0722 * reference[i + 2];
            meanA += a;
            meanB += b;
            peak = std::max(peak, std::abs(b));
            ++samples;
        }
        if (samples < 2) return 1.0;
        meanA /= samples;
        meanB /= samples;
        long double varA = 0.0;
        long double varB = 0.0;
        long double covariance = 0.0;
        for (std::size_t i = 0; i + 3 < image.size(); i += 4) {
            const long double a = 0.2126L * image[i] + 0.7152L * image[i + 1] + 0.0722L * image[i + 2];
            const long double b = 0.2126L * reference[i] + 0.7152L * reference[i + 1] + 0.0722L * reference[i + 2];
            const long double da = a - meanA;
            const long double db = b - meanB;
            varA += da * da;
            varB += db * db;
            covariance += da * db;
        }
        const long double denom = static_cast<long double>(samples - 1);
        varA /= denom;
        varB /= denom;
        covariance /= denom;
        const long double c1 = (0.01L * peak) * (0.01L * peak);
        const long double c2 = (0.03L * peak) * (0.03L * peak);
        const long double numerator = (2.0L * meanA * meanB + c1) * (2.0L * covariance + c2);
        const long double denominator = (meanA * meanA + meanB * meanB + c1) * (varA + varB + c2);
        return denominator > 0.0L ? static_cast<double>(numerator / denominator) : 1.0;
    }

    class AlphaResearch final : public gfx::research::Application {
    public:
        explicit AlphaResearch(LaunchOptions options) :
            Application({
                .title = "gfx-research-alpha",
                .width = options.galleryWidth?960:1600,
                .height = options.galleryWidth?540:900,
                .vsync = false
            }),
            launchOptions_(std::move(options)) {}

    private:
        bool on_init() override {
            root_ = GFX_RESEARCH_SOURCE_DIR;
            if (!loadShaders()) return false;
            // Gallery captures are offscreen and independent of desktop scaling or monitor size.
            renderWidth_ = launchOptions_.galleryWidth ? launchOptions_.galleryWidth : config().width;
            renderHeight_ = launchOptions_.galleryWidth ? renderWidth_ * 9 / 16 : config().height;
            if (!createTargets(renderWidth_, renderHeight_)) return false;

            plane_ = gfx::research::make_plane(20.0f, 8);
            card_ = gfx::research::make_plane(1.0f, 1);
            gallery_.create();
            gallery_.block=gfx::research::make_cube(1.f);
            sphere_ = gfx::research::make_uv_sphere(1.0f, 72, 36);
            sponzaLoaded_ = sponza_.load(gfx::research::model_path(gfx::research::ModelAsset::Sponza));
            dragonLoaded_ = dragon_.load(gfx::research::model_path(gfx::research::ModelAsset::Dragon));
            suzanneLoaded_ = suzanne_.load(gfx::research::model_path(gfx::research::ModelAsset::Suzanne));
            teapotLoaded_ = teapot_.load(gfx::research::model_path(gfx::research::ModelAsset::Teapot));
            if(std::filesystem::exists(root_/"assets/bunny.obj")) bunnyLoaded_=bunny_.load(root_/"assets/bunny.obj");
            curtainTextureLoaded_ = curtainTexture_.load(gfx::research::asset_path("models/textures/sponza_curtain_blue_diff.tga"), true, true);
            foliageTextureLoaded_ = foliageTexture_.load(gfx::research::asset_path("models/textures/vase_plant.tga"), true, true);

            resetCamera(false);

            glEnable(GL_DEPTH_TEST);
            glDisable(GL_CULL_FACE);
            glDisable(GL_BLEND);

            glCreateQueries(GL_TIME_ELAPSED, 1, &benchmarkQuery_);
            glCreateQueries(GL_TIMESTAMP, 10, stageQueries_.data());
            glCreateQueries(GL_ANY_SAMPLES_PASSED, 1, &peelProbe_);
            if (!launchOptions_.profile.empty()) startBenchmark(launchOptions_.profile);
            return true;
        }
        void on_resize(int width, int height) override {
            if (launchOptions_.galleryWidth || benchmarkRunning_ || width <= 0 || height <= 0) return;
            if (!createTargets(width,height)) throw std::runtime_error("Framebuffer resize failed");
            renderWidth_=width; renderHeight_=height;
        }
        void on_shutdown() override {
            if(aoMap_) {glDeleteTextures(1,&aoMap_);aoMap_=0;}
            if (coverageMask_) glDeleteTextures(1,&coverageMask_);
            if (historyTexture_) glDeleteTextures(1,&historyTexture_);
            if (benchmarkQuery_) glDeleteQueries(1,&benchmarkQuery_);
            if(stageQueries_[0]) glDeleteQueries(10,stageQueries_.data());
            if(peelProbe_) glDeleteQueries(1,&peelProbe_);
        }
        bool loadShaders() {
            using S=gfx::research::ShaderStage;
            using F=gfx::research::ShaderFile;
            auto graphics=[&](gfx::research::Shader& shader,const char* vert,const char* frag) {
                const F files[]={{S::Vertex,root_/vert},{S::Fragment,root_/frag}};
                return shader.load(files);
            };
            auto compute=[&](gfx::research::Shader& shader,const char* path) {
                const F files[]={{S::Compute,root_/path}}; return shader.load(files);
            };
            const F layeredFiles[]={{S::Vertex,root_/"shaders/scene.vert"},{S::Geometry,root_/"shaders/layered_wboit.geom"},{S::Fragment,root_/"shaders/transparent_layered_wboit.frag"}};
            return graphics(overdrawShader_,"shaders/scene.vert","shaders/overdraw.frag")
                && graphics(opaqueShader_,"shaders/scene.vert","shaders/opaque_gbuffer.frag")
                && graphics(patternOpaqueShader_,"shaders/scene.vert","shaders/pattern_opaque.frag")
                && graphics(patternCaptureShader_,"shaders/scene.vert","shaders/pattern_capture.frag")
                && graphics(patternCoverageShader_,"shaders/scene.vert","shaders/pattern_coverage.frag")
                && graphics(patternDepthCaptureShader_,"shaders/scene.vert","shaders/pattern_capture_depth.frag")
                && graphics(patternDepthCoverageShader_,"shaders/scene.vert","shaders/pattern_coverage_depth.frag")
                && compute(patternResolveShader_,"shaders/pattern_resolve.comp")
                && compute(patternOrderedShader_,"shaders/pattern_resolve_ordered.comp")
                && compute(ablationShader_,"shaders/pattern_resolve_ablation.comp")
                && graphics(deferredDitherShader_,"shaders/scene.vert","shaders/deferred_dither.frag")
                && compute(deferredDitherFilter_,"shaders/deferred_dither_filter.comp")
                && graphics(stochasticShader_,"shaders/scene.vert","shaders/stochastic_single.frag")
                && graphics(hybridTailShader_,"shaders/scene.vert","shaders/hybrid_tail.frag")
                && graphics(hybridResolveShader_,"shaders/fullscreen.vert","shaders/hybrid_resolve.frag")
                && compute(patternBinnedShader_,"shaders/pattern_resolve_binned.comp")
                && compute(deferredLightingShader_,"shaders/deferred_lighting_full.comp")
                && compute(ssaoLightingShader_,"shaders/deferred_lighting_ssao.comp")
                && graphics(rawDitherShader_,"shaders/scene.vert","shaders/raw_dither.frag")
                && graphics(layeredSupportShader_,"shaders/scene.vert","shaders/layered_wboit_support.frag")
                && graphics(forwardShader_,"shaders/scene.vert","shaders/forward_reference.frag")
                && graphics(depthPeelShader_,"shaders/scene.vert","shaders/depth_peel.frag")
                && graphics(depthPeelAccumulateShader_,"shaders/fullscreen.vert","shaders/depth_peel_accumulate.frag")
                && graphics(depthPeelResolveShader_,"shaders/fullscreen.vert","shaders/depth_peel_resolve.frag")
                && graphics(wboitShader_,"shaders/scene.vert","shaders/transparent_wboit.frag")
                && graphics(wboitResolveShader_,"shaders/fullscreen.vert","shaders/wboit_resolve.frag")
                && layeredWboitShader_.load(layeredFiles)
                && graphics(globalRevealShader_,"shaders/scene.vert","shaders/global_reveal.frag")
                && graphics(layeredResolveShader_,"shaders/fullscreen.vert","shaders/layered_wboit_resolve.frag")
                && graphics(displayShader_,"shaders/fullscreen.vert","shaders/display.frag");
        }
        bool createTargets(int width,int height) {
            if (width<=0 || height<=0) return false;
            if(aoMap_) {glDeleteTextures(1,&aoMap_);aoMap_=0;}
            const gfx::research::ColorAttachmentDesc gbuffer[]={{GL_RGBA16F,GL_NEAREST,GL_NEAREST},{GL_RGBA16F,GL_NEAREST,GL_NEAREST},{GL_RGBA16F,GL_NEAREST,GL_NEAREST}};
            const gfx::research::ColorAttachmentDesc hdr[]={{GL_RGBA16F,GL_NEAREST,GL_NEAREST}};
            const gfx::research::ColorAttachmentDesc peelAccum[]={{GL_RGBA16F,GL_NEAREST,GL_NEAREST},{GL_R32F,GL_NEAREST,GL_NEAREST}};
            const gfx::research::ColorAttachmentDesc support[]={{GL_R32F,GL_NEAREST,GL_NEAREST},{GL_RGBA8,GL_NEAREST,GL_NEAREST}};
            const gfx::research::ColorAttachmentDesc result[]={{GL_RGBA16F,GL_NEAREST,GL_NEAREST},{GL_RGBA16F,GL_NEAREST,GL_NEAREST}};
            if (coverageMask_) { glDeleteTextures(1,&coverageMask_); coverageMask_=0; }
            if(historyTexture_) {glDeleteTextures(1,&historyTexture_);historyTexture_=0;}
            historyFrames_=0; phase_=0;
            // Baseline targets are allocated by the testbed, not part of the production WPDT path.
            return opaqueGBuffer_.create(width,height,gbuffer,true,GL_DEPTH_COMPONENT32F)
                && opaqueLit_.create(width,height,hdr,false)
                && layeredSupportTarget_.create(width,height,support,true,GL_DEPTH_COMPONENT32F)
                && resultTarget_.create(width,height,result,true,GL_DEPTH_COMPONENT32F)
                && referenceTarget_.create(width,height,hdr,false)
                && depthPeelA_.create(width,height,hdr,true,GL_DEPTH_COMPONENT32F)
                && depthPeelB_.create(width,height,hdr,true,GL_DEPTH_COMPONENT32F)
                && depthPeelAccum_.create(width,height,peelAccum,false)
                && wboitTarget_.create(width,height) && layeredWboitTarget_.create(width,height);
        }
        void ensureCoverageMask() {
            const int words = anchoredMethod(method_) ? 5 : 3;
            if (coverageMask_ && coverageWords_==words) return;
            if (coverageMask_) glDeleteTextures(1,&coverageMask_);
            glCreateTextures(GL_TEXTURE_2D_ARRAY,1,&coverageMask_);
            glTextureStorage3D(coverageMask_,1,GL_R32UI,renderWidth_,renderHeight_,words);
            glTextureParameteri(coverageMask_,GL_TEXTURE_MIN_FILTER,GL_NEAREST);
            glTextureParameteri(coverageMask_,GL_TEXTURE_MAG_FILTER,GL_NEAREST);
            coverageWords_=words;
        }
        void setObjectUniforms(
            gfx::research::Shader& shader,
            const glm::mat4& model,
            const glm::mat4& viewProjection,
            const glm::vec3& color,
            const float roughness,
            const float alpha,
            const int alphaMode
        ) {
            shader.bind();
            shader.set_mat4("uModel", model);
            shader.set_mat4("uMvp", viewProjection * model);
            shader.set_vec3("uEye", camera_.position());
            shader.set_vec3("uBaseColor", color);
            shader.set_float("uRoughness", roughness);
            shader.set_float("uAlpha", alpha);
            shader.set_int("uAlphaMode", alphaMode);
            shader.set_int("uLightCount", lightCount_);
            shader.set_int("uUseBaseTexture", 0);
        }

        void drawOpaqueMesh(
            gfx::research::Shader& shader,
            const gfx::research::Mesh& mesh,
            const glm::mat4& model,
            const glm::vec3& color,
            const float roughness,
            const int pattern,
            const glm::mat4& viewProjection
        ) {
            setObjectUniforms(shader, model, viewProjection, color, roughness, 1.0f, 0);
            shader.set_int("uPattern", pattern);
            mesh.draw();
        }

        void drawOpaqueModel(
            gfx::research::Shader& shader,
            const gfx::research::Model& modelData,
            const glm::mat4& model,
            const glm::vec3& color,
            const float roughness,
            const int pattern,
            const glm::mat4& viewProjection
        ) {
            setObjectUniforms(shader, model, viewProjection, color, roughness, 1.0f, 0);
            shader.set_int("uPattern", pattern);
            modelData.draw();
        }

        void drawOpaqueScene(gfx::research::Shader& shader, const glm::mat4& viewProjection) {
            if (!showSponza_) {
                drawOpaqueMesh(
                    shader,
                    plane_,
                    glm::translate(glm::mat4(1.0f), {0.0f, -0.02f, 0.0f}),
                    {0.16f, 0.17f, 0.19f},
                    0.58f,
                    1,
                    viewProjection
                );
            }

            if (showSponza_ && sponzaLoaded_) {
                // The Sponza OBJ includes a subfloor. Its courtyard sits 0.4663
                // units above the bounding-box base at the original 14-unit scale.
                const bool figure=figures::isFigure(transparentGeometry_);
                const float galleryScale=2.85f;
                const auto floor=figure?glm::vec3(0.f,-.4663f*galleryScale,0.f):SPONZA_GROUND_POSITION;
                const glm::mat4 model = fittedSceneTransform(sponza_,floor,
                    SPONZA_TARGET_SIZE*(figure?galleryScale:1.f),SPONZA_YAW_RADIANS);
                shader.bind();
                shader.set_mat4("uModel", model);
                shader.set_mat4("uMvp", viewProjection * model);
                shader.set_vec3("uEye", camera_.position());
                shader.set_int("uPattern", 0);
                sponza_.draw(shader);
            }
            if(figures::isFigure(transparentGeometry_)){
                gallery_.pedestal(transparentGeometry_,sphere_,[&](const auto& mesh,const auto& transform,auto tint){
                    drawOpaqueMesh(shader,mesh,transform,tint,.27f,0,viewProjection);
                });
            }
            if (dragonLoaded_ && transparentGeometry_<9) {
                drawOpaqueModel(
                    shader,
                    dragon_,
                    fittedModelTransform(dragon_, {-2.55f, 0.0f, -1.35f}, 1.35f, 0.35f),
                    {0.30f, 0.12f, 0.08f},
                    0.28f,
                    0,
                    viewProjection
                );
            }
            if (suzanneLoaded_ && transparentGeometry_<9) {
                drawOpaqueModel(
                    shader,
                    suzanne_,
                    fittedModelTransform(suzanne_, {2.45f, 0.0f, -1.45f}, 1.25f, -0.35f),
                    {0.10f, 0.30f, 0.18f},
                    0.34f,
                    0,
                    viewProjection
                );
            }
            if (teapotLoaded_ && transparentGeometry_<9) {
                drawOpaqueModel(
                    shader,
                    teapot_,
                    fittedModelTransform(teapot_, {0.0f, 0.0f, -2.85f}, 1.10f, 0.0f),
                    {0.18f, 0.16f, 0.34f},
                    0.22f,
                    0,
                    viewProjection
                );
            }
        }

        template<typename DrawFn>
        void drawTransparentObjects(gfx::research::Shader& shader, const glm::mat4& viewProjection, DrawFn&& draw, const int onlyObject = -1, bool sorted = false) {
            struct Pending { float depth; std::function<void()> execute; };
            std::vector<Pending> pending;
            if(sorted) pending.reserve(32);
            int objectIndex = 0;
            int nextSlot = 1;
            const auto submit = [&](const auto& mesh, glm::mat4 model, glm::vec3 color, float roughness, float alpha, int alphaMode, const gfx::research::Texture2D* texture, unsigned int ditherSeed) {
                const int currentObject = objectIndex++;
                constexpr bool isModel=std::is_same_v<std::remove_cvref_t<decltype(mesh)>,gfx::research::Model>;
                bool dual=true;
                glm::vec3 localCenter(0.f);
                if constexpr(isModel) localCenter=(mesh.bounds_min()+mesh.bounds_max())*.5f;
                else dual=&mesh==&sphere_;
                const int slot = nextSlot;
                nextSlot += dual ? 2 : 1;
                const bool pattern = &shader == &patternCaptureShader_ || &shader == &patternCoverageShader_ || &shader == &patternDepthCaptureShader_ || &shader == &patternDepthCoverageShader_ || &shader == &overdrawShader_;
                // No object is discarded on kernel overflow.
                if (onlyObject >= 0 && currentObject != onlyObject) return;
                model = glm::translate(glm::mat4(1.0f), transparentMotionOffset_) * model;
                auto execute=[&, meshPtr=&mesh, model, color, roughness, alpha, alphaMode, texture, ditherSeed, currentObject, slot, dual, pattern]() {
                setObjectUniforms(shader, model, viewProjection, color, roughness, alpha, alphaMode);
                if (pattern) {
                    shader.set_int("uKernel", kernel_);
                    shader.set_int("uPhase", phase_);
                    shader.set_int("uSlotBase", slot);
                    shader.set_int("uTwoSidedLayer", dual ? 1 : 0);
                }
                (void)ditherSeed;
                shader.set_uint("uSurfaceId", static_cast<unsigned int>(currentObject + 1));
                const bool useTexture = texture && texture->id() != 0;
                shader.set_int("uUseBaseTexture", useTexture ? 1 : 0);
                if (useTexture) {
                    texture->bind(3);
                }
                draw(*meshPtr);
                };
                if(sorted) {
                    const float depth=(viewProjection*model*glm::vec4(localCenter,1.f)).w;
                    pending.push_back({depth,std::move(execute)});
                } else execute();
            };

            const auto verticalCard = [&](const glm::vec3& position, const glm::vec2& size, const float yawAroundY, const glm::vec3& color, const float roughness, const float alpha, const int alphaMode, const gfx::research::Texture2D* texture, unsigned int ditherSeed) {
                glm::mat4 model(1.0f);
                model = glm::translate(model, position);
                // The card mesh starts in the XZ plane. Rotate it upright first, then
                // apply the user-controlled yaw around the world Y axis.
                model = glm::rotate(model, yawAroundY, glm::vec3(0.0f, 1.0f, 0.0f));
                model = glm::rotate(model, 1.57079632679f, glm::vec3(1.0f, 0.0f, 0.0f));
                model = glm::scale(model, glm::vec3(size.x, 1.0f, size.y));
                submit(card_, model, color, roughness, alpha, alphaMode, texture, ditherSeed);
            };

            const gfx::research::Texture2D* curtain = curtainTextureLoaded_ ? &curtainTexture_ : nullptr;
            const gfx::research::Texture2D* foliage = foliageTextureLoaded_ ? &foliageTexture_ : nullptr;

            if (transparentGeometry_ == 0 || transparentGeometry_ == 4) {
                verticalCard({1.45f, 1.45f, 0.04f}, {3.2f, 2.6f}, 1.57079632679f, {0.06f, 0.82f, 1.00f}, 0.08f, alpha_, alphaMode_, curtain, 11u);
            }

            if (transparentGeometry_ == 1 || transparentGeometry_ == 4) {
                glm::mat4 model(1.0f);
                model = glm::translate(model, {1.60f, 1.30f, 0.02f});
                model = glm::scale(model, glm::vec3(0.72f));
                submit(sphere_, model, {1.00f, 0.28f, 0.06f}, 0.16f, alpha_, alphaMode_, nullptr, 23u);
            }

            if (transparentGeometry_ == 2 || transparentGeometry_ == 4) {
                verticalCard({1.10f, 1.30f, -0.85f}, {1.55f, 2.00f}, 1.20f, {0.12f, 1.00f, 0.28f}, 0.46f, alpha_, 2, foliage, 37u);
            }

            if (transparentGeometry_ == 3) {
                verticalCard({2.05f, 1.35f, 0.22f}, {1.80f, 2.25f}, 1.57079632679f, {0.00f, 0.75f, 1.00f}, 0.12f, alpha_, alphaMode_, curtain, 41u);
                verticalCard({1.30f, 1.35f, -0.10f}, {1.80f, 2.25f}, 1.57079632679f, {1.00f, 0.24f, 0.00f}, 0.28f, alpha_, alphaMode_, curtain, 53u);
            }

            if (transparentGeometry_ == 4) {
                verticalCard({1.78f, 1.18f, 0.42f}, {1.20f, 1.45f}, 0.78539816339f, {0.00f, 0.75f, 1.00f}, 0.12f, alpha_, alphaMode_, curtain, 41u);
                verticalCard({1.18f, 1.34f, -0.34f}, {1.05f, 1.35f}, 1.57079632679f, {1.00f, 0.24f, 0.00f}, 0.28f, alpha_, alphaMode_, curtain, 53u);
                for (int i = 0; i < 5; ++i) {
                    verticalCard(
                        {1.15f + 0.32f * static_cast<float>(i % 2), 0.82f + 0.42f * static_cast<float>(i), -0.85f - 0.22f * static_cast<float>(i)},
                        {0.92f, 0.92f},
                        -0.25f + 0.13f * static_cast<float>(i),
                        {0.18f, 1.00f, 0.22f},
                        0.46f,
                        alpha_,
                        2,
                        foliage,
                        101u + static_cast<unsigned int>(i)
                    );
                }
            }

            if (transparentGeometry_ == 5) {
                verticalCard({1.86f, 1.18f, 0.46f}, {1.25f, 1.50f}, 0.78539816339f, {0.00f, 0.75f, 1.00f}, 0.10f, alpha_, alphaMode_, curtain, 141u);
                verticalCard({1.12f, 1.32f, -0.36f}, {1.05f, 1.35f}, 1.57079632679f, {1.00f, 0.24f, 0.00f}, 0.24f, alpha_, alphaMode_, curtain, 153u);
            }

            if (transparentGeometry_ >= 6 && transparentGeometry_ <= 8) {
                const int count = std::clamp(transparentLayers_, 1, MAX_TRANSPARENT_LAYERS);
                const float half = 0.5f * static_cast<float>(count - 1);
                for (int i = count - 1; i >= 0; --i) {
                    const float fi = static_cast<float>(i);
                    const float centered = (fi - half) * std::min(1.0f, 15.0f/std::max(float(count-1),1.0f));
                    const glm::vec3 color(
                        0.35f + 0.55f * (0.5f + 0.5f * std::sin(fi * 1.7f)),
                        0.30f + 0.60f * (0.5f + 0.5f * std::sin(fi * 2.3f + 1.0f)),
                        0.35f + 0.55f * (0.5f + 0.5f * std::sin(fi * 1.1f + 2.0f))
                    );
                    verticalCard(
                        {1.58f + 0.04f * centered, 1.28f + 0.015f * centered, 0.12f - 0.095f * fi * std::min(1.0f, 15.0f/std::max(float(count-1),1.0f))},
                        {transparentGeometry_==8?.035f:1.10f, 1.24f},
                        1.57079632679f+(transparentGeometry_==7?.46f*std::sin(fi*1.71f):0.f),
                        color,
                        0.18f + 0.02f * fi,
                        alpha_,
                        alphaMode_,
                        (i & 1) == 0 ? curtain : nullptr,
                        200u + static_cast<unsigned int>(i)
                    );
                }
            }
            // All new test scenes share the same submission path, materials and IDs.
            const auto ellipsoid=[&](glm::vec3 center,glm::vec3 radius,glm::vec3 color,float a,float rough=.18f,float tilt=0.f){
                auto m=glm::translate(glm::mat4(1.f),center);
                m=glm::rotate(m,tilt,glm::vec3(1.f,0.f,0.f));
                m=glm::scale(m,radius);
                submit(sphere_,m,color,rough,a,0,nullptr,0u);
            };
            const auto transparentModel=[&](const gfx::research::Model& asset,glm::vec3 ground,float size,float yaw,glm::vec3 color,float a){
                submit(asset,fittedModelTransform(asset,ground,size,yaw),color,.24f,a,0,nullptr,0u);
            };
            const auto smoke=[&](int count,float size,float a){
                for(int i=0;i<count;++i){
                    const float fi=float(i), t=(fi+.5f)/float(count);
                    // Fixed, reproducible soft sprites in an ellipsoidal cloud.
                    const glm::vec3 center(1.45f+.75f*(t-.5f),1.25f+.42f*std::sin(fi*2.399963f),.68f*std::cos(fi*2.399963f));
                    const glm::vec3 dir=camera_.position()-center;
                    const float yaw=std::atan2(dir.x,dir.z);
                    const float scale=size*(.78f+.30f*(.5f+.5f*std::sin(fi*1.71f)));
                    verticalCard(center,{scale,scale},yaw,{.60f+.17f*t,.69f+.10f*t,.78f-.10f*t},.86f,a,4,nullptr,0u);
                }
            };
            if(transparentGeometry_==9){
                ellipsoid({1.55f,1.30f,.38f},{.70f,.70f,.70f},{.13f,.80f,.98f},alpha_);
                ellipsoid({1.28f,1.36f,-.35f},{.72f,.72f,.72f},{.98f,.32f,.16f},alpha_);
                ellipsoid({1.80f,1.55f,-.04f},{.52f,.52f,.52f},{.44f,.98f,.23f},alpha_);
                ellipsoid({1.08f,.95f,.06f},{.56f,.56f,.56f},{.78f,.23f,.90f},alpha_);
            }
            if(transparentGeometry_==10 || transparentGeometry_==14){
                if(dragonLoaded_)transparentModel(dragon_,{1.45f,.68f,.20f},1.60f,1.0f,{.14f,.83f,.80f},alpha_);
                if(suzanneLoaded_)transparentModel(suzanne_,{1.67f,.83f,-.40f},1.25f,-.5f,{.94f,.30f,.15f},alpha_);
                if(teapotLoaded_)transparentModel(teapot_,{1.12f,.78f,.36f},1.16f,.2f,{.50f,.29f,.95f},alpha_);
                ellipsoid({1.47f,1.25f,-.08f},{.60f,.60f,.60f},{.92f,.85f,.20f},alpha_);
                if(transparentGeometry_==14)smoke(12,1.35f,alpha_*.65f);
            }
            if(transparentGeometry_==11){
                if(bunnyLoaded_) transparentModel(bunny_,{1.50f,.64f,.10f},1.52f,1.57f,{.90f,.67f,.30f},alpha_);
                else {
                    // Procedural rabbit, not the Stanford Bunny: closed ellipsoid parts,
                    // each with separate front/back surface IDs.
                    const glm::vec3 gold(.90f,.67f,.30f);
                    ellipsoid({1.48f,1.02f,.10f},{.38f,.46f,.48f},gold,alpha_);
                    ellipsoid({1.57f,1.48f,.25f},{.31f,.31f,.29f},gold,alpha_);
                    ellipsoid({1.55f,1.88f,.12f},{.105f,.39f,.105f},gold,alpha_,.16f,.17f);
                    ellipsoid({1.56f,1.88f,.39f},{.105f,.39f,.105f},gold,alpha_,.16f,-.20f);
                    ellipsoid({1.48f,.69f,-.10f},{.28f,.16f,.26f},gold,alpha_);
                    ellipsoid({1.48f,.69f,.32f},{.28f,.16f,.26f},gold,alpha_);
                    ellipsoid({1.45f,1.04f,-.40f},{.20f,.20f,.20f},gold,alpha_);
                }
                ellipsoid({1.72f,1.21f,-.29f},{.63f,.63f,.63f},{.14f,.55f,1.f},alpha_);
                ellipsoid({1.24f,1.40f,.48f},{.55f,.55f,.55f},{.36f,1.f,.63f},alpha_);
            }
            if(transparentGeometry_==12) smoke(std::clamp(transparentLayers_,1,24),1.65f,alpha_);
            if(transparentGeometry_==13){
                const int count=std::clamp(transparentLayers_,1,24);
                for(int i=0;i<count;++i){const float fi=float(i);
                    verticalCard({1.45f+.48f*std::sin(fi*1.73f),1.25f+.40f*std::cos(fi*2.11f),.74f*std::sin(fi*2.399963f)},
                      {1.02f,.98f},1.57f+.85f*std::sin(fi*2.4f),{.18f+.13f*std::sin(fi),.75f,.25f},.65f,alpha_,2,foliage,0u);
                }
            }
            if(transparentGeometry_==15){
                const glm::vec3 center(1.45f,1.35f,0.f);
                const auto eye=camera_.position();
                const auto axis=glm::normalize(glm::vec3(eye.x-center.x,0.f,eye.z-center.z));
                const float yaw=std::atan2(axis.x,axis.z);
                for(int i=0;i<3;++i){
                    const glm::vec3 colors[]={{.95f,.15f,.12f},{.12f,.90f,.20f},{.14f,.25f,.95f}};
                    verticalCard(center+axis*(.24f*float(i-1)),{1.45f,1.40f},yaw,colors[i],.35f,alpha_,0,nullptr,0u);
                }
            }
            if(figures::isFigure(transparentGeometry_)){
                gallery_.panes(transparentGeometry_,[&](const auto& mesh,const auto& transform,auto tint,int index){
                    submit(mesh,transform,tint,.17f,alpha_,alphaMode_,nullptr,501u+unsigned(index));
                });
            }
            if(nextSlot>64)throw std::runtime_error("Scene exceeds the 63 surface-slot budget");
            if(sorted){
                // Perspective clip.w is positive camera-space depth. Off-axis distance
                // must not change the order of parallel planes.
                std::stable_sort(pending.begin(),pending.end(),[](const Pending& a,const Pending& b){return a.depth>b.depth;});
                for(auto& d:pending)d.execute();
            }
        }

        void clearLightingTarget(gfx::research::Framebuffer& target) {
            target.bind();
            glViewport(0, 0, renderWidth_, renderHeight_);
            glDisable(GL_DEPTH_TEST);
            glDisable(GL_BLEND);
            const float clear[] = {0.0f, 0.0f, 0.0f, 0.0f};
            glClearBufferfv(GL_COLOR, 0, clear);
            gfx::research::Framebuffer::bind_default();
        }

        void bindDeferredLighting(
            gfx::research::Framebuffer& gBuffer,
            gfx::research::Framebuffer& output,
            const bool
        ) {
            const bool ao=aoMode_!=0 && patternMethod(method_);
            auto& shader=ao?ssaoLightingShader_:deferredLightingShader_;
            shader.bind();
            glBindTextureUnit(0, gBuffer.color(0));
            glBindTextureUnit(1, gBuffer.color(1));
            glBindTextureUnit(2, gBuffer.color(2));
            glBindImageTexture(0, output.color(0), 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA16F);
            shader.set_int("uAlbedo", 0);
            shader.set_int("uNormal", 1);
            shader.set_int("uPosition", 2);
            shader.set_vec3("uEye", camera_.position());
            shader.set_int("uLightCount", lightCount_);
            if(ao){
                if(!aoMap_){glCreateTextures(GL_TEXTURE_2D,1,&aoMap_);glTextureStorage2D(aoMap_,1,GL_R16F,renderWidth_,renderHeight_);glTextureParameteri(aoMap_,GL_TEXTURE_MIN_FILTER,GL_NEAREST);glTextureParameteri(aoMap_,GL_TEXTURE_MAG_FILTER,GL_NEAREST);glTextureParameteri(aoMap_,GL_TEXTURE_WRAP_S,GL_CLAMP_TO_EDGE);glTextureParameteri(aoMap_,GL_TEXTURE_WRAP_T,GL_CLAMP_TO_EDGE);}
                glBindImageTexture(1,aoMap_,0,GL_FALSE,0,GL_WRITE_ONLY,GL_R16F);
                shader.set_int("uAoMode",aoMode_);
                shader.set_float("uAoStrength",aoStrength_);
            }

        }

        void renderFullRateDeferredLighting(gfx::research::Framebuffer& gBuffer, gfx::research::Framebuffer& output) {
            clearLightingTarget(output);
            glMemoryBarrier(GL_FRAMEBUFFER_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT | GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
            bindDeferredLighting(gBuffer, output, false);

            constexpr unsigned int localSize = 256u;
            constexpr unsigned int maxGroupsX = 65535u;
            const std::size_t pixelCount = static_cast<std::size_t>(renderWidth_) * static_cast<std::size_t>(renderHeight_);
            const unsigned int totalGroups = static_cast<unsigned int>((pixelCount + localSize - 1u) / localSize);
            if (totalGroups > 0u) {
                const unsigned int groupsX = std::min(totalGroups, maxGroupsX);
                const unsigned int groupsY = (totalGroups + groupsX - 1u) / groupsX;
                glDispatchCompute(groupsX, groupsY, 1u);
            }
            glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT | GL_FRAMEBUFFER_BARRIER_BIT);
        }

        

        

        

        

        

        

        void renderOpaqueAttributes(const glm::mat4& viewProjection, bool pattern = false) {
            opaqueGBuffer_.bind();
            glViewport(0, 0, renderWidth_, renderHeight_);
            glEnable(GL_DEPTH_TEST);
            glDepthMask(GL_TRUE);
            glDisable(GL_BLEND);
            const float clearAlbedo[] = {0.02f, 0.025f, 0.035f, 1.0f};
            const float clearNormal[] = {0.5f, 0.5f, 1.0f, 0.0f};
            const float clearPosition[] = {0.0f, 0.0f, 0.0f, 0.0f};
            glClearBufferfv(GL_COLOR, 0, clearAlbedo);
            glClearBufferfv(GL_COLOR, 1, clearNormal);
            glClearBufferfv(GL_COLOR, 2, clearPosition);
            glClear(GL_DEPTH_BUFFER_BIT);
            glDepthFunc(GL_LESS);
            drawOpaqueScene(pattern ? patternOpaqueShader_ : opaqueShader_, viewProjection);
        }
        void renderOpaque(const glm::mat4& viewProjection) {
            renderOpaqueAttributes(viewProjection);
            renderFullRateDeferredLighting(opaqueGBuffer_,opaqueLit_);
        }

        void renderLayeredSupport(const glm::mat4& viewProjection, const int onlyObject = -1) {
            glBlitNamedFramebuffer(
                opaqueGBuffer_.id(), layeredSupportTarget_.id(),
                0, 0, renderWidth_, renderHeight_,
                0, 0, renderWidth_, renderHeight_,
                GL_DEPTH_BUFFER_BIT, GL_NEAREST
            );
            layeredSupportTarget_.bind();
            glViewport(0, 0, renderWidth_, renderHeight_);
            const float clearSupport[] = {0.0f, 0.0f, 0.0f, 0.0f};
            const float clearGuide[] = {0.0f, 0.0f, 0.0f, 0.0f};
            glClearBufferfv(GL_COLOR, 0, clearSupport);
            glClearBufferfv(GL_COLOR, 1, clearGuide);
            glEnable(GL_DEPTH_TEST);
            glDepthMask(GL_TRUE);
            glDisable(GL_BLEND);
            drawTransparentObjects(layeredSupportShader_, viewProjection, [](const auto& mesh) { mesh.draw(); }, onlyObject);
        }


        

        void renderRawDither(const glm::mat4& viewProjection) {
            auto& dither=method_==METHOD_STOCHASTIC_SINGLE?stochasticShader_:rawDitherShader_;
            glNamedFramebufferReadBuffer(opaqueLit_.id(), GL_COLOR_ATTACHMENT0);
            glNamedFramebufferDrawBuffer(resultTarget_.id(), GL_COLOR_ATTACHMENT0);
            glBlitNamedFramebuffer(
                opaqueLit_.id(), resultTarget_.id(),
                0, 0, renderWidth_, renderHeight_,
                0, 0, renderWidth_, renderHeight_,
                GL_COLOR_BUFFER_BIT, GL_NEAREST
            );
            glBlitNamedFramebuffer(
                opaqueGBuffer_.id(), resultTarget_.id(),
                0, 0, renderWidth_, renderHeight_,
                0, 0, renderWidth_, renderHeight_,
                GL_DEPTH_BUFFER_BIT, GL_NEAREST
            );
            const float clearMeta[] = {0.0f, 0.0f, 0.0f, 0.0f};
            const GLenum resultBuffers[] = {GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1};
            glNamedFramebufferDrawBuffers(resultTarget_.id(), 2, resultBuffers);
            glClearNamedFramebufferfv(resultTarget_.id(), GL_COLOR, 1, clearMeta);
            resultTarget_.bind();
            glViewport(0, 0, renderWidth_, renderHeight_);
            glEnable(GL_DEPTH_TEST);
            glDepthMask(GL_TRUE);
            glDisable(GL_BLEND);
            dither.bind();
            dither.set_int("uOpaqueDepth", 0);
            glBindTextureUnit(0, opaqueGBuffer_.depth());
            drawTransparentObjects(dither, viewProjection, [](const auto& mesh) { mesh.draw(); });
        }

        void renderClassicForward(const glm::mat4& viewProjection) {
            glNamedFramebufferReadBuffer(opaqueLit_.id(), GL_COLOR_ATTACHMENT0);
            glNamedFramebufferDrawBuffer(resultTarget_.id(), GL_COLOR_ATTACHMENT0);
            glBlitNamedFramebuffer(
                opaqueLit_.id(), resultTarget_.id(),
                0, 0, renderWidth_, renderHeight_,
                0, 0, renderWidth_, renderHeight_,
                GL_COLOR_BUFFER_BIT, GL_NEAREST
            );
            glBlitNamedFramebuffer(
                opaqueGBuffer_.id(), resultTarget_.id(),
                0, 0, renderWidth_, renderHeight_,
                0, 0, renderWidth_, renderHeight_,
                GL_DEPTH_BUFFER_BIT, GL_NEAREST
            );
            resultTarget_.bind();
            glViewport(0, 0, renderWidth_, renderHeight_);
            glEnable(GL_DEPTH_TEST);
            glDepthFunc(GL_LEQUAL);
            glDepthMask(GL_FALSE);
            glEnable(GL_BLEND);
            glBlendEquation(GL_FUNC_ADD);
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
            forwardShader_.bind();
            glBindTextureUnit(0, layeredSupportTarget_.color(0));
            glBindTextureUnit(1, opaqueGBuffer_.depth());
            forwardShader_.set_int("uNearestOnly", 0);

            // Deliberately no transparency sorting: this is the conventional
            // fixed draw-order alpha-blending baseline. Its result depends on the
            // application's submission order whenever transparent fragments overlap.
            drawTransparentObjects(forwardShader_, viewProjection, [](const auto& mesh) { mesh.draw(); });

            glDisable(GL_BLEND);
            glDepthMask(GL_TRUE);
            glDepthFunc(GL_LESS);
        }

        void renderSortedForward(const glm::mat4& viewProjection) {
            glNamedFramebufferReadBuffer(opaqueLit_.id(), GL_COLOR_ATTACHMENT0);
            glNamedFramebufferDrawBuffer(resultTarget_.id(), GL_COLOR_ATTACHMENT0);
            glBlitNamedFramebuffer(
                opaqueLit_.id(), resultTarget_.id(),
                0, 0, renderWidth_, renderHeight_,
                0, 0, renderWidth_, renderHeight_,
                GL_COLOR_BUFFER_BIT, GL_NEAREST
            );
            glBlitNamedFramebuffer(
                opaqueGBuffer_.id(), resultTarget_.id(),
                0, 0, renderWidth_, renderHeight_,
                0, 0, renderWidth_, renderHeight_,
                GL_DEPTH_BUFFER_BIT, GL_NEAREST
            );
            resultTarget_.bind();
            glViewport(0, 0, renderWidth_, renderHeight_);
            glEnable(GL_DEPTH_TEST);
            glDepthFunc(GL_LEQUAL);
            glDepthMask(GL_FALSE);
            glEnable(GL_BLEND);
            glBlendEquation(GL_FUNC_ADD);
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
            forwardShader_.bind();
            glBindTextureUnit(0, layeredSupportTarget_.color(0));
            glBindTextureUnit(1, opaqueGBuffer_.depth());
            forwardShader_.set_int("uNearestOnly", 0);
            drawTransparentObjects(forwardShader_,viewProjection,[](const auto& mesh){mesh.draw();},-1,true);
            glDisable(GL_BLEND);
            glDepthMask(GL_TRUE);
            glDepthFunc(GL_LESS);
        }

        void renderPeelLayers(const glm::mat4& viewProjection, int peelCount, bool probe=false) {
            const float clearColor[] = {0.0f, 0.0f, 0.0f, 0.0f};
            const float clearDepth = 1.0f;

            const GLenum accumBuffers[]={GL_COLOR_ATTACHMENT0,GL_COLOR_ATTACHMENT1};
            glNamedFramebufferDrawBuffers(depthPeelAccum_.id(),probe?2:1,accumBuffers);
            glClearNamedFramebufferfv(depthPeelAccum_.id(), GL_COLOR, 0, clearColor);
            if(probe)glClearNamedFramebufferfv(depthPeelAccum_.id(), GL_COLOR, 1, clearColor);

            for (int layer = 0; layer < peelCount+int(probe); ++layer) {
                gfx::research::Framebuffer& current = (layer & 1) == 0 ? depthPeelA_ : depthPeelB_;
                gfx::research::Framebuffer& previous = (layer & 1) == 0 ? depthPeelB_ : depthPeelA_;

                glClearNamedFramebufferfv(current.id(), GL_COLOR, 0, clearColor);
                glClearNamedFramebufferfv(current.id(), GL_DEPTH, 0, &clearDepth);
                current.bind();
                glViewport(0, 0, renderWidth_, renderHeight_);
                glEnable(GL_DEPTH_TEST);
                glDepthFunc(GL_LESS);
                glDepthMask(GL_TRUE);
                glDisable(GL_BLEND);

                depthPeelShader_.bind();
                glBindTextureUnit(1, opaqueGBuffer_.depth());
                glBindTextureUnit(2, layer == 0 ? opaqueGBuffer_.depth() : previous.depth());
                depthPeelShader_.set_int("uOpaqueDepth", 1);
                depthPeelShader_.set_int("uPrevDepth", 2);
                depthPeelShader_.set_int("uFirstLayer", layer == 0 ? 1 : 0);
                depthPeelShader_.set_int("uStrictDepth", transparentGeometry_>=9 ? 1 : 0);
                const bool checking=layer==peelCount;
                if(checking) glBeginQuery(GL_ANY_SAMPLES_PASSED,peelProbe_);
                drawTransparentObjects(depthPeelShader_, viewProjection, [](const auto& mesh) { mesh.draw(); });
                if(checking) {glEndQuery(GL_ANY_SAMPLES_PASSED);GLuint exists=0;glGetQueryObjectuiv(peelProbe_,GL_QUERY_RESULT,&exists);referenceOverflow_=exists!=0;break;}

                depthPeelAccum_.bind();
                glViewport(0, 0, renderWidth_, renderHeight_);
                glDisable(GL_DEPTH_TEST);
                glDepthMask(GL_FALSE);
                glEnable(GL_BLEND);
                glBlendEquation(GL_FUNC_ADD);
                glBlendFuncSeparatei(0,GL_ONE_MINUS_DST_ALPHA, GL_ONE, GL_ONE_MINUS_DST_ALPHA, GL_ONE);
                if(probe){glBlendEquationi(1,GL_FUNC_ADD);glBlendFunci(1,GL_ONE,GL_ONE);}
                depthPeelAccumulateShader_.bind();
                glBindTextureUnit(0, current.color(0));
                depthPeelAccumulateShader_.set_int("uLayer", 0);
                fullscreen_.draw();
                glDisable(GL_BLEND);
                glDepthMask(GL_TRUE);
            }

        }
        void renderDepthPeeledReference(const glm::mat4& viewProjection, bool probe=false) {
            renderPeelLayers(viewProjection,transparentGeometry_>=9?64:REFERENCE_PEEL_LAYERS,probe);
            referenceTarget_.bind();
            glViewport(0, 0, renderWidth_, renderHeight_);
            glDisable(GL_DEPTH_TEST);
            glDepthMask(GL_FALSE);
            glDisable(GL_BLEND);
            depthPeelResolveShader_.bind();
            glBindTextureUnit(0, depthPeelAccum_.color(0));
            glBindTextureUnit(1, opaqueLit_.color(0));
            depthPeelResolveShader_.set_int("uAccum", 0);
            depthPeelResolveShader_.set_int("uOpaque", 1);
            fullscreen_.draw();
            glDepthMask(GL_TRUE);
            glDepthFunc(GL_LESS);
        }

        // Practical hybrid baseline: two exact depth peels, then weighted tail.
        // Not a verbatim reproduction of any published hybrid implementation.
        void renderHybrid(const glm::mat4& vp) {
            renderPeelLayers(vp,2);
            wboitTarget_.clear();wboitTarget_.bind();glViewport(0,0,renderWidth_,renderHeight_);
            glDisable(GL_DEPTH_TEST);glDepthMask(GL_FALSE);glEnable(GL_BLEND);
            glBlendEquationi(0,GL_FUNC_ADD);glBlendEquationi(1,GL_FUNC_ADD);
            glBlendFunci(0,GL_ONE,GL_ONE);glBlendFunci(1,GL_ZERO,GL_ONE_MINUS_SRC_COLOR);
            hybridTailShader_.bind();glBindTextureUnit(0,opaqueGBuffer_.depth());glBindTextureUnit(2,depthPeelB_.depth());
            hybridTailShader_.set_float("uDepthExponent",wboitDepthExponent_);
            hybridTailShader_.set_int("uStrictDepth",transparentGeometry_>=9 ? 1 : 0);
            drawTransparentObjects(hybridTailShader_,vp,[](const auto& mesh){mesh.draw();});
            glDisable(GL_BLEND);glDepthMask(GL_TRUE);
            const GLenum bufs[]={GL_COLOR_ATTACHMENT0,GL_COLOR_ATTACHMENT1};glNamedFramebufferDrawBuffers(resultTarget_.id(),2,bufs);
            resultTarget_.bind();glViewport(0,0,renderWidth_,renderHeight_);
            hybridResolveShader_.bind();glBindTextureUnit(0,opaqueLit_.color(0));glBindTextureUnit(1,wboitTarget_.accumulation());glBindTextureUnit(2,wboitTarget_.revealage());glBindTextureUnit(3,depthPeelAccum_.color(0));fullscreen_.draw();
        }
        void renderWboit(const glm::mat4& viewProjection) {
            wboitTarget_.clear();
            wboitTarget_.bind();
            glViewport(0, 0, renderWidth_, renderHeight_);
            glDisable(GL_DEPTH_TEST);
            glDepthMask(GL_FALSE);
            glEnable(GL_BLEND);
            glBlendEquationi(0, GL_FUNC_ADD);
            glBlendEquationi(1, GL_FUNC_ADD);
            glBlendFunci(0, GL_ONE, GL_ONE);
            glBlendFunci(1, GL_ZERO, GL_ONE_MINUS_SRC_COLOR);
            wboitShader_.bind();
            glBindTextureUnit(0, opaqueGBuffer_.depth());
            wboitShader_.set_float("uDepthExponent", wboitDepthExponent_);
            drawTransparentObjects(wboitShader_, viewProjection, [](const auto& mesh) { mesh.draw(); });
            glDisable(GL_BLEND);
            glDepthMask(GL_TRUE);

            const GLenum resultBuffers[] = {GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1};
            glNamedFramebufferDrawBuffers(resultTarget_.id(), 2, resultBuffers);
            resultTarget_.bind();
            glViewport(0, 0, renderWidth_, renderHeight_);
            const float clearColor[] = {0.0f, 0.0f, 0.0f, 1.0f};
            const float clearMeta[] = {0.0f, 0.0f, 0.0f, 1.0f};
            glClearBufferfv(GL_COLOR, 0, clearColor);
            glClearBufferfv(GL_COLOR, 1, clearMeta);
            wboitResolveShader_.bind();
            glBindTextureUnit(0, opaqueLit_.color(0));
            glBindTextureUnit(1, wboitTarget_.accumulation());
            glBindTextureUnit(2, wboitTarget_.revealage());
            fullscreen_.draw();
        }

        void renderLayeredWboit(const glm::mat4& viewProjection) {
            renderLayeredSupport(viewProjection);
            layeredWboitTarget_.clear();

            layeredWboitTarget_.bind_global_revealage();
            glViewport(0, 0, renderWidth_, renderHeight_);
            glDisable(GL_DEPTH_TEST);
            glDepthMask(GL_FALSE);
            glEnable(GL_BLEND);
            glBlendEquation(GL_FUNC_ADD);
            glBlendFunc(GL_ZERO, GL_ONE_MINUS_SRC_COLOR);
            globalRevealShader_.bind();
            glBindTextureUnit(0, opaqueGBuffer_.depth());
            drawTransparentObjects(globalRevealShader_, viewProjection, [](const auto& mesh) { mesh.draw(); });
            glDisable(GL_BLEND);

            layeredWboitTarget_.bind_layers();
            glViewport(0, 0, renderWidth_, renderHeight_);
            glEnable(GL_BLEND);
            glBlendEquationi(0, GL_FUNC_ADD);
            glBlendEquationi(1, GL_FUNC_ADD);
            glBlendFunci(0, GL_ONE, GL_ONE);
            glBlendFunci(1, GL_ZERO, GL_ONE_MINUS_SRC_COLOR);
            layeredWboitShader_.bind();
            glBindTextureUnit(0, opaqueGBuffer_.depth());
            glBindTextureUnit(1, layeredSupportTarget_.color(0));
            layeredWboitShader_.set_float("uDepthExponent", wboitDepthExponent_);
            layeredWboitShader_.set_float("uNearPlane", 0.03f);
            layeredWboitShader_.set_float("uFarPlane", 250.0f);
            layeredWboitShader_.set_float("uLayerDepthSpan", layeredDepthSpan_);
            layeredWboitShader_.set_int("uBinCount", 8);
            drawTransparentObjects(layeredWboitShader_, viewProjection, [](const auto& mesh) { mesh.draw(); });
            glDisable(GL_BLEND);
            glDepthMask(GL_TRUE);

            const GLenum resultBuffers[] = {GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1};
            glNamedFramebufferDrawBuffers(resultTarget_.id(), 2, resultBuffers);
            resultTarget_.bind();
            glViewport(0, 0, renderWidth_, renderHeight_);
            const float clearColor[] = {0.0f, 0.0f, 0.0f, 1.0f};
            const float clearMeta[] = {0.0f, 0.0f, 0.0f, 1.0f};
            glClearBufferfv(GL_COLOR, 0, clearColor);
            glClearBufferfv(GL_COLOR, 1, clearMeta);
            layeredResolveShader_.bind();
            glBindTextureUnit(0, opaqueLit_.color(0));
            glBindTextureUnit(1, layeredWboitTarget_.accumulation());
            glBindTextureUnit(2, layeredWboitTarget_.revealage());
            glBindTextureUnit(3, layeredWboitTarget_.global_revealage());
            layeredResolveShader_.set_int("uBinCount", 8);
            fullscreen_.draw();
        }

        unsigned int selectedOutputTexture() const {
            return method_ == METHOD_DEPTH_PEEL_REFERENCE ? referenceTarget_.color(0) : rawDeferredDither(method_)?opaqueLit_.color(0):resultTarget_.color(0);
        }

        void displaySelected(const int windowWidth, const int windowHeight, gfx::research::Framebuffer* photo=nullptr) {
            if(photo)photo->bind();else gfx::research::Framebuffer::bind_default();
            glViewport(0, 0, windowWidth, windowHeight);
            glDisable(GL_DEPTH_TEST);
            glDisable(GL_BLEND);
            displayShader_.bind();
            glBindTextureUnit(0, selectedOutputTexture());
            displayShader_.set_int("uImage", 0);
            displayShader_.set_int("uToneMap", 1);
            glBindTextureUnit(1,aoMap_);
            displayShader_.set_int("uAoDebug",!benchmarkRunning_ && patternMethod(method_) && aoMode_ && aoDebug_ && aoMap_ ? 1:0);
            fullscreen_.draw();
        }

#include "gallery_controls.inl"
        void resetCamera(const bool releaseMouse = true) {
            camera_.set_target(SPONZA_ORBIT_CENTER);
            camera_.set_distance(DEFAULT_CAMERA_DISTANCE);
            camera_.set_yaw(DEFAULT_CAMERA_YAW);
            camera_.set_pitch(DEFAULT_CAMERA_PITCH);
            camera_.set_fov(DEFAULT_CAMERA_FOV);
            camera_.set_clip(DEFAULT_CAMERA_NEAR, DEFAULT_CAMERA_FAR);
            if (!benchmarkRunning_ && figures::isFigure(transparentGeometry_)) figurePose();
            if (releaseMouse && cameraMouseCaptured_) {
                if (glfwRawMouseMotionSupported()) glfwSetInputMode(window(), GLFW_RAW_MOUSE_MOTION, GLFW_FALSE);
                glfwSetInputMode(window(), GLFW_CURSOR, GLFW_CURSOR_NORMAL);
                cameraMouseCaptured_ = false;
            }
        }

        void updateCamera(const gfx::research::FrameInfo& frame) {
            if (benchmarkRunning_) return;

            ImGuiIO& io = ImGui::GetIO();
            const bool rightMouseDown = glfwGetMouseButton(window(), GLFW_MOUSE_BUTTON_RIGHT) == GLFW_PRESS;
            if (rightMouseDown && !io.WantCaptureMouse) {
                double x = 0.0;
                double y = 0.0;
                glfwGetCursorPos(window(), &x, &y);
                if (!cameraMouseCaptured_) {
                    cameraMouseCaptured_ = true;
                    cameraLastMouseX_ = x;
                    cameraLastMouseY_ = y;
                    glfwSetInputMode(window(), GLFW_CURSOR, GLFW_CURSOR_DISABLED);
                    if (glfwRawMouseMotionSupported()) glfwSetInputMode(window(), GLFW_RAW_MOUSE_MOTION, GLFW_TRUE);
                } else {
                    const float dx = static_cast<float>(x - cameraLastMouseX_);
                    const float dy = static_cast<float>(y - cameraLastMouseY_);
                    cameraLastMouseX_ = x;
                    cameraLastMouseY_ = y;
                    camera_.yaw() -= dx * CAMERA_MOUSE_SENSITIVITY;
                    camera_.pitch() = std::clamp(camera_.pitch() - dy * CAMERA_MOUSE_SENSITIVITY, -1.39626f, 1.39626f);
                }
            } else if (cameraMouseCaptured_) {
                if (glfwRawMouseMotionSupported()) glfwSetInputMode(window(), GLFW_RAW_MOUSE_MOTION, GLFW_FALSE);
                glfwSetInputMode(window(), GLFW_CURSOR, GLFW_CURSOR_NORMAL);
                cameraMouseCaptured_ = false;
            }

            if (!io.WantCaptureMouse && std::abs(io.MouseWheel) > 1e-6f) {
                const float zoomFactor = std::exp(-io.MouseWheel * 0.12f);
                camera_.distance() = std::clamp(camera_.distance() * zoomFactor, CAMERA_MIN_DISTANCE, CAMERA_MAX_DISTANCE);
            }

            if (io.WantCaptureKeyboard) return;
            if (glfwGetKey(window(), GLFW_KEY_R) == GLFW_PRESS) {
                if (!cameraResetPressed_) resetCamera();
                cameraResetPressed_ = true;
            } else {
                cameraResetPressed_ = false;
            }

            const float dt = std::min(frame.delta_seconds, 0.05f);
            const float fast = glfwGetKey(window(), GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS ? CAMERA_FAST_MULTIPLIER : 1.0f;
            const float orbitStep = CAMERA_KEY_ORBIT_SPEED * fast * dt;
            const float zoomStep = CAMERA_KEY_ZOOM_SPEED * fast * dt;

            if (glfwGetKey(window(), GLFW_KEY_A) == GLFW_PRESS) camera_.yaw() += orbitStep;
            if (glfwGetKey(window(), GLFW_KEY_D) == GLFW_PRESS) camera_.yaw() -= orbitStep;
            if (glfwGetKey(window(), GLFW_KEY_Q) == GLFW_PRESS) camera_.pitch() = std::clamp(camera_.pitch() - orbitStep, -1.39626f, 1.39626f);
            if (glfwGetKey(window(), GLFW_KEY_E) == GLFW_PRESS) camera_.pitch() = std::clamp(camera_.pitch() + orbitStep, -1.39626f, 1.39626f);
            if (glfwGetKey(window(), GLFW_KEY_W) == GLFW_PRESS) camera_.distance() = std::max(CAMERA_MIN_DISTANCE, camera_.distance() - zoomStep);
            if (glfwGetKey(window(), GLFW_KEY_S) == GLFW_PRESS) camera_.distance() = std::min(CAMERA_MAX_DISTANCE, camera_.distance() + zoomStep);
        }


        void renderPattern(const glm::mat4& vp) {
            // Static-scene temporal accumulation: reset on every view/material/config change.
            const bool temporal=temporalMethod(method_) && kernel_>1;
            const std::array<int,9> state={method_,kernel_,alphaMode_,lightCount_,transparentGeometry_,transparentLayers_,int(showSponza_),aoMode_,0};
            bool same=state==historyState_ && alpha_==historyAlpha_ && (aoMode_==0||aoStrength_==historyAoStrength_) && transparentMotionOffset_==historyMotion_;
            for(int c=0;c<4;++c) for(int r=0;r<4;++r) same=same && vp[c][r]==historyVP_[c][r];
            if(!temporal || !same) {historyFrames_=0;phase_=0;}
            historyState_=state;historyAlpha_=alpha_;historyAoStrength_=aoStrength_;historyMotion_=transparentMotionOffset_;historyVP_=vp;
            if(temporal && !historyTexture_) {
                glCreateTextures(GL_TEXTURE_2D,1,&historyTexture_);
                glTextureStorage2D(historyTexture_,1,GL_RGBA16F,renderWidth_,renderHeight_);
                glTextureParameteri(historyTexture_,GL_TEXTURE_MIN_FILTER,GL_NEAREST);
                glTextureParameteri(historyTexture_,GL_TEXTURE_MAG_FILTER,GL_NEAREST);
            }
            const bool stages=profileStages_ && !benchmarkRunning_;
            const auto beginStage=[&](int i){if(stages)patternTimers_[i].begin();stageBegin(i);};
            const auto endStage=[&](int i){if(stages){patternTimers_[i].end();if(patternTimers_[i].has_result())patternStageMs_[i]=patternTimers_[i].milliseconds();}stageEnd(i);};
            beginStage(0);
            renderOpaqueAttributes(vp,true);
            endStage(0);
            if(kernel_>1) {
                beginStage(1);
                ensureCoverageMask();
                // Preserve original opaque depth for edge-aware background reconstruction.
                glBlitNamedFramebuffer(opaqueGBuffer_.id(),resultTarget_.id(),0,0,renderWidth_,renderHeight_,0,0,renderWidth_,renderHeight_,GL_DEPTH_BUFFER_BIT,GL_NEAREST);
                const GLuint zero=0;
                glClearTexImage(coverageMask_,0,GL_RED_INTEGER,GL_UNSIGNED_INT,&zero);
                glMemoryBarrier(GL_TEXTURE_UPDATE_BARRIER_BIT | GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
                glColorMask(GL_FALSE,GL_FALSE,GL_FALSE,GL_FALSE);
                glDepthMask(GL_FALSE);
                glBindImageTexture(0,coverageMask_,0,GL_TRUE,0,GL_READ_WRITE,GL_R32UI);
                drawTransparentObjects(anchoredMethod(method_)?patternDepthCoverageShader_:patternCoverageShader_,vp,[](const auto& mesh){mesh.draw();});
                glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT);
                endStage(1);
                beginStage(2);
                glColorMask(GL_TRUE,GL_TRUE,GL_TRUE,GL_TRUE);
                glDepthMask(GL_TRUE);
                glBindTextureUnit(4,coverageMask_);
                drawTransparentObjects(anchoredMethod(method_)?patternDepthCaptureShader_:patternCaptureShader_,vp,[](const auto& mesh){mesh.draw();});
                endStage(2);
            } else if(stages){patternStageMs_[1]=patternStageMs_[2]=0.0;}
            beginStage(3);
            renderFullRateDeferredLighting(opaqueGBuffer_,opaqueLit_);
            endStage(3);
            beginStage(4);
            gfx::research::Framebuffer::bind_default();
            auto& resolve=anchoredMethod(method_)?(ablation_?ablationShader_:patternOrderedShader_):binnedMethod(method_)?patternBinnedShader_:patternResolveShader_;
            resolve.bind();
            glBindTextureUnit(0,opaqueLit_.color(0));
            glBindTextureUnit(1,opaqueGBuffer_.depth());
            glBindTextureUnit(2,kernel_>1?coverageMask_:0);
            glBindTextureUnit(3,opaqueGBuffer_.color(2));
            glBindTextureUnit(4,resultTarget_.depth());
            glBindTextureUnit(5,temporal?historyTexture_:0);
            glBindImageTexture(0,resultTarget_.color(0),0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA16F);
            glBindImageTexture(1,resultTarget_.color(1),0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA16F);
            resolve.set_int("uKernel",kernel_);
            if(ablation_)resolve.set_int("uAblation",ablation_);
            resolve.set_int("uHistoryFrames",temporal?historyFrames_:0);
            glDispatchCompute((renderWidth_+7)/8,(renderHeight_+7)/8,1);
            glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT | GL_FRAMEBUFFER_BARRIER_BIT | GL_TEXTURE_UPDATE_BARRIER_BIT);
            if(temporal) {
                glCopyImageSubData(resultTarget_.color(0),GL_TEXTURE_2D,0,0,0,0,historyTexture_,GL_TEXTURE_2D,0,0,0,0,renderWidth_,renderHeight_,1);
                glMemoryBarrier(GL_TEXTURE_UPDATE_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT);
                historyFrames_=std::min(historyFrames_+1,15);
                phase_=(phase_+1)%65520;
            }
            endStage(4);
        }
        void stageBegin(int i){if(recordStages_){stageUsed_[i]=true;glQueryCounter(stageQueries_[2*i],GL_TIMESTAMP);}}
        void stageEnd(int i){if(recordStages_)glQueryCounter(stageQueries_[2*i+1],GL_TIMESTAMP);}
        void renderMethod(const glm::mat4& vp) {
            if (patternMethod(method_)) { renderPattern(vp); return; }
            if(deferredDither(method_)) {
                historyFrames_=0;phase_=0;
                stageBegin(0);renderOpaqueAttributes(vp,true);stageEnd(0);
                stageBegin(2);deferredDitherShader_.bind();deferredDitherShader_.set_int("uStochastic",method_==METHOD_DEFERRED_STOCHASTIC||method_==METHOD_DEFERRED_STOCHASTIC_FILTER);
                drawTransparentObjects(deferredDitherShader_,vp,[](const auto& mesh){mesh.draw();});stageEnd(2);
                stageBegin(3);renderFullRateDeferredLighting(opaqueGBuffer_,opaqueLit_);stageEnd(3);
                if(!rawDeferredDither(method_)) {stageBegin(4);deferredDitherFilter_.bind();glBindTextureUnit(0,opaqueLit_.color(0));glBindImageTexture(0,resultTarget_.color(0),0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA16F);glBindImageTexture(1,resultTarget_.color(1),0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA16F);glDispatchCompute((renderWidth_+7)/8,(renderHeight_+7)/8,1);glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT|GL_TEXTURE_FETCH_BARRIER_BIT|GL_FRAMEBUFFER_BARRIER_BIT);stageEnd(4);}
                return;
            }
            historyFrames_=0;phase_=0;
            stageBegin(0);renderOpaqueAttributes(vp);stageEnd(0);
            stageBegin(3);renderFullRateDeferredLighting(opaqueGBuffer_,opaqueLit_);stageEnd(3);
            stageBegin(4);
            switch(method_) {
                case METHOD_WBOIT: renderWboit(vp); break;
                case METHOD_LAYERED_WBOIT: renderLayeredWboit(vp); break;
                case METHOD_CLASSIC_FORWARD_ALPHA: renderClassicForward(vp); break;
                case METHOD_SORTED_FORWARD_ALPHA: renderSortedForward(vp); break;
                case METHOD_RAW_DITHER: case METHOD_STOCHASTIC_SINGLE: renderRawDither(vp); break;
                case METHOD_HYBRID_TWO: renderHybrid(vp); break;
                default: renderDepthPeeledReference(vp); break;
            }
            stageEnd(4);
        }
        void on_frame(const gfx::research::FrameInfo& frame) override {
            if(launchOptions_.galleryWidth){
                exportFigures();
                close();
                return;
            }
            if (restoreSize_) { restoreSize_=false; on_resize(frame.width,frame.height); }
            updateCamera(frame);
            if (benchmarkRunning_ && !caseApplied_) applyCase();
            const auto vp=camera_.view_projection(float(renderWidth_)/float(renderHeight_));
            if (benchmarkRunning_) {
                glBeginQuery(GL_TIME_ELAPSED,benchmarkQuery_);
                renderMethod(vp);
                glEndQuery(GL_TIME_ELAPSED);
                GLuint64 ns=0; glGetQueryObjectui64v(benchmarkQuery_,GL_QUERY_RESULT,&ns);
                lastMs_=double(ns)/1e6;
                if (warmupLeft_>0) --warmupLeft_;
                else {
                    samples_.push_back(lastMs_);
                    const auto& c=cases_[caseIndex_];
                    raw_ << c.pairId << ',' << METHOD_IDS[c.method] << ',' << c.kernel << ',' << c.repeat << ',' << samples_.size() << ',' << lastMs_ << ','<<c.ablation<<'\n';
                    if (int(samples_.size())>=c.samples) finishCase(vp);
                }
            } else {
                gpuTimer_.begin(); renderMethod(vp); gpuTimer_.end();
                if (gpuTimer_.has_result()) lastMs_=gpuTimer_.milliseconds();
            }
            displaySelected(frame.width,frame.height);
            if(!benchmarkRunning_ && (saveClean_ || ImGui::IsKeyPressed(ImGuiKey_F9,false))){
                saveClean_=false;
                const auto name=std::string(TRANSPARENT_GEOMETRY_IDS[transparentGeometry_])+"-"+METHOD_IDS[method_]+"-"+
                    std::to_string(std::chrono::system_clock::now().time_since_epoch().count())+".png";
                const auto path=launchOptions_.galleryRoot/name;
                if(!gfx::research::save_framebuffer_png(path,frame.width,frame.height))
                    throw std::runtime_error("Cannot save clean capture");
                std::cout<<path.string()<<'\n';
            }
        }
        void on_gui(const gfx::research::FrameInfo& frame) override {
            if (!ImGui::Begin("Transparency Research")) { ImGui::End(); return; }
            ImGui::Text("%.1f FPS | full pipeline GPU %.3f ms",fps(),lastMs_);
            if (ImGui::BeginTabBar("Sections")) {
                if (ImGui::BeginTabItem("Method")) {
                    if (!benchmarkRunning_) {
                        ImGui::Combo("Method",&method_,METHOD_LABELS.data(),int(METHOD_LABELS.size()));
                        ImGui::SliderInt("Kernel N x N",&kernel_,1,8);
                        if(patternMethod(method_)){
                            const char* modes[]={"Off","Naive SSAO","Alpha-weighted SSAO"};
                            ImGui::Combo("SSAO (experimental)",&aoMode_,modes,3);
                            if(aoMode_){
                                ImGui::SliderFloat("SSAO strength",&aoStrength_,0.f,1.f);
                                ImGui::Checkbox("AO mask preview only",&aoDebug_);
                                ImGui::TextWrapped("Applied to lit scene before transparency reconstruction. Mask preview is display-only.");
                            }
                        }
                        if(patternMethod(method_)) {
                            if(ImGui::Checkbox("Profile GPU passes",&profileStages_)) {for(auto& t:patternTimers_)t.reset();patternStageMs_.fill(0.0);}
                            if(profileStages_) {
                                ImGui::Text("Opaque %.3f | coverage %.3f ms",patternStageMs_[0],patternStageMs_[1]);
                                ImGui::Text("Capture %.3f | lighting %.3f ms",patternStageMs_[2],patternStageMs_[3]);
                                ImGui::Text("Resolve + history %.3f ms",patternStageMs_[4]);
                            }
                        }
                        ImGui::Text("Max local slots: %d",kernel_*kernel_-1);
                        ImGui::TextWrapped(anchoredMethod(method_) ? "Two exact + two approximate depth anchors; sampled residual, 2x2/3x3 micro-patterns." : binnedMethod(method_) ? "Eight depth strata; no per-layer sorting; designed for low-opacity stacks." : "One nearest sample per ID; all surfaces contribute coverage/revealage.");
                        ImGui::Combo("Alpha field",&alphaMode_,ALPHA_MODE_LABELS.data(),int(ALPHA_MODE_LABELS.size()));
                        if(ImGui::Combo("Geometry",&transparentGeometry_,TRANSPARENT_GEOMETRY_LABELS.data(),int(TRANSPARENT_GEOMETRY_LABELS.size()))){
                            if(figures::isFigure(transparentGeometry_))selectFigure(transparentGeometry_);
                            else resetCamera();
                        }
                        if(figures::isFigure(transparentGeometry_)){
                            if(ImGui::Button("Figure preset"))selectFigure(transparentGeometry_);
                            ImGui::SameLine();
                            if(ImGui::Button("Detail"))figurePose(true);
                            if(!sponzaLoaded_)ImGui::TextDisabled("Sponza missing. Preview uses the floor.");
                        }
                        if(ImGui::Button("Save clean PNG (F9)"))saveClean_=true;
                        ImGui::SliderFloat("Opacity",&alpha_,0.0f,1.0f);
                        if ((transparentGeometry_>=6&&transparentGeometry_<=8)||transparentGeometry_==12||transparentGeometry_==13) ImGui::SliderInt("Layers",&transparentLayers_,1,MAX_TRANSPARENT_LAYERS);
                        ImGui::SliderInt("Point lights",&lightCount_,1,256);
                        ImGui::Checkbox("Sponza",&showSponza_);
                    }
                    ImGui::EndTabItem();
                }
                if (ImGui::BeginTabItem("Camera")) {
                    if (!benchmarkRunning_) {
                        ImGui::SliderFloat("Distance",&camera_.distance(),CAMERA_MIN_DISTANCE,CAMERA_MAX_DISTANCE);
                        ImGui::SliderAngle("Yaw",&camera_.yaw(),-180.0f,180.0f);
                        ImGui::SliderAngle("Pitch",&camera_.pitch(),-80.0f,80.0f);
                        if (ImGui::Button("Reset camera")) resetCamera();
                    }
                    ImGui::EndTabItem();
                }
                if (ImGui::BeginTabItem("Tests")) {
                    if (!benchmarkRunning_) {
                        if (ImGui::Button("Publication test")) startBenchmark("paper");
                    } else {
                        ImGui::Text("Case %zu / %zu",caseIndex_+1,cases_.size());
                        if (ImGui::Button("Stop")) stopBenchmark();
                    }
                    ImGui::TextWrapped("%s",output_.string().c_str());
                    ImGui::EndTabItem();
                }
                ImGui::EndTabBar();
            }
            ImGui::End();
        }
        void startBenchmark(const std::string& profile) {
            if (profile!="smoke" && profile!="quick" && profile!="paper" && profile!="paper-preview" && profile!="stress" && profile!="scenes" && profile!="scenes-preview" && profile!="ssao" && profile!="ssao-preview") throw std::runtime_error("Unknown profile");
            const bool smoke=profile=="smoke", paper=profile=="paper", preview=profile=="paper-preview"||profile=="scenes-preview"||profile=="ssao-preview", stress=profile=="stress", scenes=profile=="scenes"||profile=="scenes-preview", aoTest=profile=="ssao"||profile=="ssao-preview";
            if((paper||scenes||aoTest) && (!sponzaLoaded_ || !curtainTextureLoaded_ || !foliageTextureLoaded_)) throw std::runtime_error("Publication test requires Sponza and curtain/foliage textures. Check assets.");
            if((paper||scenes||aoTest||profile=="paper-preview")&&(!dragonLoaded_||!suzanneLoaded_||!teapotLoaded_))throw std::runtime_error("Publication test requires Dragon, Suzanne and Teapot assets");
            output_=launchOptions_.benchmarkOutput;
            if (launchOptions_.profile.empty()) output_/=(profile+"-"+std::to_string(std::chrono::system_clock::now().time_since_epoch().count()));
            if (std::filesystem::exists(output_) && !std::filesystem::is_empty(output_)) throw std::runtime_error("Benchmark output must be empty");
            std::filesystem::create_directories(output_/"captures");
            raw_.open(output_/"timing_raw.csv"); summary_.open(output_/"timing_summary.csv"); quality_.open(output_/"quality.csv");
            stagesOut_.open(output_/"pipeline_stages.csv");memoryOut_.open(output_/"memory.csv");sequenceOut_.open(output_/"temporal.csv");
            measureOverdraw_=true;
            aoMode_=0;aoDebug_=false;aoStrength_=0.75f;
            overdrawOut_.open(output_/"overdraw.csv");
            workloadOut_.open(output_/"sample_workload.csv");
            if (!raw_ || !summary_ || !quality_ || !stagesOut_ || !memoryOut_ || !sequenceOut_ || !overdrawOut_ || !workloadOut_) throw std::runtime_error("Cannot open benchmark CSVs");
            raw_ << "pair_id,method,kernel,repeat,sample,gpu_ms,ablation\n";
            summary_ << "pair_id,method,kernel,repeat,width,height,geometry,layers,alpha_mode,alpha,lights,mean_ms,median_ms,p95_ms,stddev_ms,min_ms,max_ms,ablation,experiment,camera,sequence,sponza\n";
            quality_ << "pair_id,method,kernel,rmse,relative_rmse,psnr,global_ssim,gradient_rmse,alpha_rmse,alpha_mae,false_positive_fraction,false_negative_fraction,ablation,experiment,roi_rmse,edge_rmse,local_ssim,roi_ssim,roi_fraction,reference_overflow,reference_valid,ms_ssim\n";
            stagesOut_<<"pair_id,method,kernel,repeat,ablation,stage,sample,gpu_ms\n";
            memoryOut_<<"pair_id,method,kernel,ablation,width,height,logical_bpp,logical_bytes,testbed_nominal_texture_bytes\n";
            sequenceOut_<<"pair_id,method,kernel,ablation,sequence,frame,history_frames,rmse,temporal_residual_rmse,reference_overflow,reference_valid\n";
            overdrawOut_<<"pair_id,width,height,pixels,covered_pixels,fragments,mean_all,mean_covered,p95_covered,max_overdraw,duplicate_slot_pixels,duplicate_slot_fragments,background_visible_pixels,reference_count_mismatch_pixels,reference_missing_fragments,reference_extra_fragments\n";
            workloadOut_<<"pair_id,method,kernel,valid_gbuffer_samples,transparent_samples,opaque_samples,empty_samples\n";
            std::ofstream manifest(output_/"manifest.txt");
            manifest << "profile="<<profile<<"\nrenderer="<<glString(GL_RENDERER)<<"\nversion="<<glString(GL_VERSION)<<"\ntiming=whole opaque+transparent+lighting+resolve pipeline, no display or capture\nreference=24 depth peels for original scenes (legacy 2e-7 separation); 64 for additional scenes (strict representable depth); extra overflow probe outside timing, alpha from accumulated opacity\n";
            manifest<<"vendor="<<glString(GL_VENDOR)<<"\nglsl="<<glString(GL_SHADING_LANGUAGE_VERSION)<<"\nsponza="<<sponzaLoaded_<<"\ncurtain="<<curtainTextureLoaded_<<"\nfoliage="<<foliageTextureLoaded_<<"\ndragon="<<dragonLoaded_<<"\nsuzanne="<<suzanneLoaded_<<"\nteapot="<<teapotLoaded_<<"\nbunny_asset="<<bunnyLoaded_<<"\nforward_sort=view_depth_stable\nsuite=unified_center_camera\nssao=optional 12-tap world-space screen-space modulation of lit radiance; strength=0.75; AO-on cases have no depth-peel quality reference\nreference_audit=static and sequence count comparison with independent material/depth-filtered overdraw; mismatch invalidates quality\nlayered_wboit=custom Gaussian bins; clamp far tail to supported span\noverdraw_preview=visible transparent fragments per pixel; fixed scale 0,1,4,8,16,24,32+; not quad overdraw\n";
            cases_.clear(); referencePair_.clear(); cachedReference_.clear(); cachedAccum_.clear();
            if(paper||preview||scenes||aoTest) {
                for(const auto& j:(aoTest?publication::ao_plan(preview):scenes?publication::scene_plan(preview):publication::publication_plan(preview))) {const auto& a=j.scene;const auto& v=j.variant;
                    if(!launchOptions_.experimentFilter.empty()&&a.experiment!=launchOptions_.experimentFilter)continue;
                    const std::string id=a.experiment+"-"+std::to_string(a.width)+"x"+std::to_string(a.height)+"-g"+std::to_string(a.geometry)+"-l"+std::to_string(a.layers)+"-a"+scalarToken(a.alpha)+"-m"+std::to_string(a.alphaMode)+"-lights"+std::to_string(a.lights)+"-c"+std::to_string(a.camera)+"-s"+std::to_string(a.sequence)+"-bg"+std::to_string(a.sponza)+(a.ao?"-ao"+std::to_string(a.ao):"");
                    cases_.push_back({id,v.method,v.kernel,a.geometry,a.layers,a.alphaMode,a.lights,a.width,a.height,j.repeat,j.warmup,j.samples,a.alpha,a.capture&&j.repeat==0,a.experiment,a.camera,a.sequence,v.ablation,a.sponza,a.ao});
                }
            } else {
            const std::vector<int> kernels=stress?std::vector<int>{2,3}:smoke?std::vector<int>{1,2,3,4,8}:paper?std::vector<int>{2,3,4,5,8}:std::vector<int>{2,3,4};
            const std::vector<int> geos=stress?std::vector<int>{6}:smoke?std::vector<int>{6}:paper?std::vector<int>{0,1,2,3,4,5,6}:std::vector<int>{3,5,6};
            const std::vector<int> layerCounts=stress?std::vector<int>{24}:smoke?std::vector<int>{4,12}:paper?std::vector<int>{1,3,8,15,24}:std::vector<int>{3,8};
            const std::vector<float> alphas=stress?std::vector<float>{0.55f,0.15f}:paper?std::vector<float>{0.15f,0.5f,0.85f}:std::vector<float>{0.5f};
            const std::vector<int> lights=stress?std::vector<int>{256}:paper?std::vector<int>{8,64}:std::vector<int>{12};
            const std::vector<int> alphaModes=paper?std::vector<int>{0,1}:std::vector<int>{0};
            const std::vector<std::pair<int,int>> res=stress?std::vector<std::pair<int,int>>{{1600,900}}:paper?std::vector<std::pair<int,int>>{{1280,720}}:smoke?std::vector<std::pair<int,int>>{{320,240}}:std::vector<std::pair<int,int>>{{1280,720}};
            for (auto [w,h]:res) for (int geo:geos) for (int layers:layerCounts) {
                if (geo!=6 && layers!=layerCounts.front()) continue;
                for (float a:alphas) for(int l:lights) for(int am:alphaModes) {
                    const std::string id=std::to_string(w)+"x"+std::to_string(h)+"-g"+std::to_string(geo)+"-l"+std::to_string(layers)+"-a"+scalarToken(a)+"-m"+std::to_string(am)+"-lights"+std::to_string(l);
                    for(int repeat=0;repeat<((paper||stress)?3:1);++repeat) {
                        // Baselines once per scene; proposed kernels all share the same reference.
                        for(int method=0;method<=METHOD_DEPTH_PEEL_REFERENCE;++method) {
                            if (smoke && method>=METHOD_LAYERED_WBOIT && method<METHOD_DEPTH_PEEL_REFERENCE) continue;
                            for(int n:kernels) {
                                if(!patternMethod(method) && n!=kernels.front()) continue;
                                cases_.push_back({id,method,patternMethod(method)?n:0,geo,layers,am,l,w,h,repeat,smoke?4:(paper||stress)?32:16,smoke?5:(paper||stress)?60:20,a,repeat==0 && (smoke || stress || (am==0 && a==0.5f && l==lights.front() && w==res.front().first))});
                            }
                        }
                    }
                }
            }
            }
            if(cases_.empty())throw std::runtime_error("No matching benchmark cases");
            manifest<<"experiment_filter="<<launchOptions_.experimentFilter<<"\n";
            manifest<<"planned_cases="<<cases_.size()<<"\n";
            {std::ofstream plan(output_/"plan.csv");plan<<"pair_id,method,kernel,repeat,ablation,experiment,warmup,samples\n";for(const auto& c:cases_)plan<<c.pairId<<','<<METHOD_IDS[c.method]<<','<<c.kernel<<','<<c.repeat<<','<<c.ablation<<','<<c.experiment<<','<<c.warmup<<','<<c.samples<<'\n';}
            caseIndex_=0; caseApplied_=false; benchmarkRunning_=true; resetCamera();
        }
        void applyCase() {
            const auto& c=cases_[caseIndex_];
            if (c.width!=renderWidth_ || c.height!=renderHeight_) {
                if (!createTargets(c.width,c.height)) throw std::runtime_error("Benchmark framebuffer allocation failed");
                renderWidth_=c.width; renderHeight_=c.height;
            }
            method_=c.method; kernel_=std::max(c.kernel,1); transparentGeometry_=c.geometry; transparentLayers_=c.layers;
            alphaMode_=c.alphaMode; alpha_=c.alpha; lightCount_=c.lights; showSponza_=c.sponza;ablation_=c.ablation;aoMode_=c.ao;aoDebug_=false;
            if(!aoMode_ && aoMap_){glDeleteTextures(1,&aoMap_);aoMap_=0;}
            setCasePose(c,0);
            historyFrames_=0;phase_=0;
            if(!temporalMethod(method_) && historyTexture_){glDeleteTextures(1,&historyTexture_);historyTexture_=0;}
            if(patternMethod(method_) && kernel_>1) ensureCoverageMask();
            else if (coverageMask_) { glDeleteTextures(1,&coverageMask_); coverageMask_=0; }
            warmupLeft_=c.warmup; samples_.clear(); caseApplied_=true;
        }
        std::vector<GLuint> readSceneOverdraw(const glm::mat4& vp) {
            GLuint tex=0; glCreateTextures(GL_TEXTURE_2D_ARRAY,1,&tex);
            glTextureStorage3D(tex,1,GL_R32UI,renderWidth_,renderHeight_,3);
            const GLuint zero=0; glClearTexImage(tex,0,GL_RED_INTEGER,GL_UNSIGNED_INT,&zero);
            glMemoryBarrier(GL_TEXTURE_UPDATE_BARRIER_BIT|GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
            // No attachment alias with sampled opaque depth; no colour/depth writes.
            referenceTarget_.bind(); glViewport(0,0,renderWidth_,renderHeight_);
            glDisable(GL_DEPTH_TEST); glDisable(GL_BLEND); glDepthMask(GL_FALSE);
            glColorMask(GL_FALSE,GL_FALSE,GL_FALSE,GL_FALSE);
            glBindImageTexture(0,tex,0,GL_TRUE,0,GL_READ_WRITE,GL_R32UI);
            glBindTextureUnit(1,opaqueGBuffer_.depth());
            drawTransparentObjects(overdrawShader_,vp,[](const auto& mesh){mesh.draw();});
            glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT|GL_TEXTURE_UPDATE_BARRIER_BIT);
            const std::size_t n=std::size_t(renderWidth_)*renderHeight_;
            std::vector<GLuint> data(3*n);
            glGetTextureImage(tex,0,GL_RED_INTEGER,GL_UNSIGNED_INT,GLsizei(data.size()*sizeof(GLuint)),data.data());
            glBindImageTexture(0,0,0,GL_FALSE,0,GL_READ_WRITE,GL_R32UI);glDeleteTextures(1,&tex);
            glColorMask(GL_TRUE,GL_TRUE,GL_TRUE,GL_TRUE);glDepthMask(GL_TRUE);glEnable(GL_DEPTH_TEST);
            return data;
        }
        bool referenceCountMatches(const glm::mat4& vp) {
            const auto counts=readSceneOverdraw(vp);
            const auto peeled=readTextureRgba(depthPeelAccum_.color(1),renderWidth_,renderHeight_);
            const std::size_t n=std::size_t(renderWidth_)*renderHeight_;
            for(std::size_t i=0;i<n;++i)if(peeled[i*4]!=float(counts[i]))return false;
            return true;
        }
        void measureSceneOverdraw(const BenchmarkCase& c,const glm::mat4& vp) {
            const auto data=readSceneOverdraw(vp);
            const std::size_t n=std::size_t(renderWidth_)*renderHeight_;
            std::vector<unsigned> occupied;occupied.reserve(n);
            unsigned long long fragments=0,duplicatePixels=0,duplicateFragments=0,backgroundVisible=0;
            unsigned maxDepth=0;
            const auto peeled=readTextureRgba(depthPeelAccum_.color(1),renderWidth_,renderHeight_);
            unsigned long long mismatch=0,missing=0,extra=0;
            for(std::size_t i=0;i<n;++i){const unsigned count=data[i];fragments+=count;maxDepth=std::max(maxDepth,count);
                const unsigned pc=static_cast<unsigned>(std::max(0.f,peeled[4*i]));
                if(pc!=count){++mismatch;if(pc<count)missing+=count-pc;else extra+=pc-count;}
                if(!count)continue;
                occupied.push_back(count);
                const unsigned unique=unsigned(std::popcount(data[n+i])+std::popcount(data[2*n+i]));
                if(count>unique){++duplicatePixels;duplicateFragments+=count-unique;}
                if(cachedAccum_[4*i+3]<.999f)++backgroundVisible;
            }
            unsigned p95=0;if(!occupied.empty()){
                auto it=occupied.begin()+std::size_t(std::ceil(.95*occupied.size())-1);
                std::nth_element(occupied.begin(),it,occupied.end());p95=*it;
            }
            overdrawOut_<<c.pairId<<','<<renderWidth_<<','<<renderHeight_<<','<<n<<','<<occupied.size()<<','<<fragments<<','<<double(fragments)/double(n)<<','<<(occupied.empty()?0.:double(fragments)/occupied.size())<<','<<p95<<','<<maxDepth<<','<<duplicatePixels<<','<<duplicateFragments<<','<<backgroundVisible<<','<<mismatch<<','<<missing<<','<<extra<<'\n';
            cachedReferenceMismatch_=mismatch!=0;
            if(c.capture || c.experiment=="E12-overdraw"){
                // PFM stores exact integer counts as floats (all practical counts exact).
                std::ofstream out(output_/"captures"/(c.pairId+"-overdraw.pfm"),std::ios::binary);
                out<<"Pf\n"<<renderWidth_<<' '<<renderHeight_<<"\n-1.0\n";
                std::vector<float> counts(n);for(std::size_t i=0;i<n;++i)counts[i]=float(data[i]);
                out.write(reinterpret_cast<const char*>(counts.data()),std::streamsize(n*sizeof(float)));
                if(!out)throw std::runtime_error("Overdraw capture failed");
                const auto stem=output_/"captures"/(c.pairId+"-overdraw");
                if(!publication::save_diagnostic_png(stem.string()+".png",renderWidth_,renderHeight_,publication::overdraw_rgb(data,n)) ||
                   !publication::save_diagnostic_png(stem.string()+"-overlay.png",renderWidth_,renderHeight_,publication::overdraw_rgb(data,n,&cachedReference_)))
                    throw std::runtime_error("Overdraw PNG capture failed");
            }
        }
        void finishCase(const glm::mat4& vp) {
            const auto& c=cases_[caseIndex_];
            const auto stats=calculateStats(samples_);
            summary_<<std::setprecision(10)<<c.pairId<<','<<METHOD_IDS[c.method]<<','<<c.kernel<<','<<c.repeat<<','<<c.width<<','<<c.height<<','<<TRANSPARENT_GEOMETRY_IDS[c.geometry]<<','<<c.layers<<','<<c.alphaMode<<','<<c.alpha<<','<<c.lights<<','<<stats.mean<<','<<stats.median<<','<<stats.p95<<','<<stats.stddev<<','<<stats.minimum<<','<<stats.maximum<<','<<c.ablation<<','<<c.experiment<<','<<c.camera<<','<<c.sequence<<','<<c.sponza<<'\n';
            if(c.repeat==0) {
                if(measureOverdraw_&&patternMethod(c.method)){
                    const auto pos=readTextureRgba(opaqueGBuffer_.color(2),renderWidth_,renderHeight_);
                    unsigned long long tr=0,op=0,empty=0;
                    for(std::size_t i=3;i<pos.size();i+=4){if(pos[i]>1.5f)++tr;else if(pos[i]>.5f)++op;else ++empty;}
                    workloadOut_<<c.pairId<<','<<METHOD_IDS[c.method]<<','<<c.kernel<<','<<tr+op<<','<<tr<<','<<op<<','<<empty<<'\n';
                }
                const auto image=readTextureRgba(selectedOutputTexture(),renderWidth_,renderHeight_);
                const bool hasAlpha=patternMethod(c.method)||c.method==METHOD_WBOIT||c.method==METHOD_LAYERED_WBOIT||c.method==METHOD_HYBRID_TWO||c.method==METHOD_RAW_DITHER||c.method==METHOD_STOCHASTIC_SINGLE||deferredDither(c.method);
                const auto meta=hasAlpha?(rawDeferredDither(c.method)?image:readTextureRgba(resultTarget_.color(1),renderWidth_,renderHeight_)):std::vector<float>{};
                if(c.capture) {
                    const auto stem=output_/"captures"/(c.pairId+"-"+METHOD_IDS[c.method]+"-k"+std::to_string(c.kernel)+"-ab"+std::to_string(c.ablation));
                    if(!saveTexturePfm(stem.string()+".pfm",selectedOutputTexture(),renderWidth_,renderHeight_)) throw std::runtime_error("HDR capture failed");
                    if(c.ao && !saveTextureChannelPfm(stem.string()+"-ssao.pfm",aoMap_,renderWidth_,renderHeight_,0))throw std::runtime_error("SSAO capture failed");
                    if(hasAlpha && !saveTextureChannelPfm(stem.string()+"-alpha.pfm",rawDeferredDither(c.method)?opaqueLit_.color(0):resultTarget_.color(1),renderWidth_,renderHeight_,rawDeferredDither(c.method)?3:0)) throw std::runtime_error("Alpha capture failed");
                    if (c.method==METHOD_DEPTH_PEEL_REFERENCE) referenceTarget_.bind(); else if(rawDeferredDither(c.method))opaqueLit_.bind(); else resultTarget_.bind();
                    glReadBuffer(GL_COLOR_ATTACHMENT0);
                    gfx::research::save_framebuffer_png(stem.string()+".png",renderWidth_,renderHeight_);
                }
                // AO compatibility is qualitative; do not compare AO-on against AO-off depth peeling.
                if(c.ao==0){
                // Reference after timing, never included in the tested pipeline.
                if (referencePair_!=c.pairId) {
                    renderOpaque(vp); renderDepthPeeledReference(vp,true);
                    cachedReference_=readTextureRgba(referenceTarget_.color(0),renderWidth_,renderHeight_);
                    cachedAccum_=readTextureRgba(depthPeelAccum_.color(0),renderWidth_,renderHeight_);
                    referencePair_=c.pairId;cachedOverflow_=referenceOverflow_;cachedReferenceMismatch_=false;
                    if(measureOverdraw_)measureSceneOverdraw(c,vp);
                    if(c.capture) {saveTexturePfm(output_/"captures"/(c.pairId+"-reference.pfm"),referenceTarget_.color(0),renderWidth_,renderHeight_);saveTextureChannelPfm(output_/"captures"/(c.pairId+"-reference-alpha.pfm"),depthPeelAccum_.color(0),renderWidth_,renderHeight_,3);
                        if(measureOverdraw_){referenceTarget_.bind();glReadBuffer(GL_COLOR_ATTACHMENT0);gfx::research::save_framebuffer_png((output_/"captures"/(c.pairId+"-reference.png")).string(),renderWidth_,renderHeight_);}}

                }
                const auto& reference=cachedReference_;
                const auto& accum=cachedAccum_;
                auto im=calculateImageMetrics(image,reference);
                calculateGradientMetrics(image,reference,renderWidth_,renderHeight_,im);
                im.globalSsim=calculateGlobalLuminanceSsim(image,reference);
                const auto roi=publication::regions(image,reference,accum,renderWidth_,renderHeight_);
                double sq=0,abs=0,fp=0,fn=0; const double count=double(renderWidth_)*renderHeight_;
                if(hasAlpha) for(std::size_t i=0;i<meta.size();i+=4) {
                    const double a=meta[i+(rawDeferredDither(c.method)?3:0)],b=accum[i+3],d=a-b; sq+=d*d; abs+=std::abs(d);
                    fp+=(a>0.001 && b<=0.001); fn+=(a<=0.001 && b>0.001);
                }
                const double nan=std::numeric_limits<double>::quiet_NaN();
                quality_<<c.pairId<<','<<METHOD_IDS[c.method]<<','<<c.kernel<<','<<im.rmse<<','<<im.relativeRmse<<','<<im.psnr<<','<<im.globalSsim<<','<<im.gradientRmse<<','<<(hasAlpha?std::sqrt(sq/count):nan)<<','<<(hasAlpha?abs/count:nan)<<','<<(hasAlpha?fp/count:nan)<<','<<(hasAlpha?fn/count:nan)<<','<<c.ablation<<','<<c.experiment<<','<<roi.roi_rmse<<','<<roi.edge_rmse<<','<<roi.local_ssim<<','<<roi.roi_ssim<<','<<roi.coverage<<','<<cachedOverflow_<<','<<(!cachedOverflow_&&!cachedReferenceMismatch_)<<','<<roi.ms_ssim<<'\n';
                }
                const auto bpp=publication::logical_bpp(c.method,c.kernel)+(c.ao?2:0);const auto pix=static_cast<unsigned long long>(renderWidth_)*renderHeight_;
                // All testbed targets stay allocated (including inactive baselines): 204 base bytes/pixel + mask/history.
                memoryOut_<<c.pairId<<','<<METHOD_IDS[c.method]<<','<<c.kernel<<','<<c.ablation<<','<<c.width<<','<<c.height<<','<<bpp<<','<<pix*bpp<<','<<pix*(204+(coverageMask_?coverageWords_*4:0)+(historyTexture_?8:0)+(aoMap_?2:0))<<'\n';
            }
            if(c.experiment!="legacy") {
                // Separate pass breakdown; no timestamp instrumentation in main timing loop.
                for(int sample=0;sample<16;++sample){stageUsed_.fill(false);recordStages_=true;renderMethod(vp);recordStages_=false;
                    for(int i=0;i<5;++i)if(stageUsed_[i]){GLuint64 a=0,b=0;glGetQueryObjectui64v(stageQueries_[2*i],GL_QUERY_RESULT,&a);glGetQueryObjectui64v(stageQueries_[2*i+1],GL_QUERY_RESULT,&b);if(b>=a)stagesOut_<<c.pairId<<','<<METHOD_IDS[c.method]<<','<<c.kernel<<','<<c.repeat<<','<<c.ablation<<','<<i<<','<<sample<<','<<double(b-a)/1e6<<'\n';}
                }
                if(c.sequence && c.repeat==0) runSequence(c);
            }
            raw_.flush(); summary_.flush(); quality_.flush(); stagesOut_.flush();memoryOut_.flush();sequenceOut_.flush();overdrawOut_.flush();workloadOut_.flush();
            ++caseIndex_; caseApplied_=false;
            if(caseIndex_==cases_.size()) stopBenchmark();
        }
        void setCasePose(const BenchmarkCase& c,int frame) {
            // Fixed poses, independent of wall-clock speed. Movement starts at frame 0.
            const float yaw[]={0.f,-.35f,.35f,-.65f,.65f};const float pitch[]={0.f,.06f,-.06f,.12f,-.12f};
            camera_.set_yaw(DEFAULT_CAMERA_YAW+yaw[std::clamp(c.camera,0,4)]+(c.sequence==2?.25f*std::sin(float(frame)*.13f):0.f));
            camera_.set_pitch(DEFAULT_CAMERA_PITCH+pitch[std::clamp(c.camera,0,4)]);camera_.set_distance(DEFAULT_CAMERA_DISTANCE);
            transparentMotionOffset_=c.sequence==3?glm::vec3(0.f,0.f,.25f*std::sin(float(frame)*.16f)):glm::vec3(0.f);
        }
        void runSequence(const BenchmarkCase& c) {
            historyFrames_=0;phase_=0;std::vector<float> prev,prevRef;bool prevValid=false;
            for(int f=0;f<32;++f){setCasePose(c,f);const auto vp=camera_.view_projection(float(renderWidth_)/float(renderHeight_));renderMethod(vp);const int hist=historyFrames_;
                auto im=readTextureRgba(selectedOutputTexture(),renderWidth_,renderHeight_);
                renderOpaque(vp);renderDepthPeeledReference(vp,true);auto ref=readTextureRgba(referenceTarget_.color(0),renderWidth_,renderHeight_);
                const bool valid=!referenceOverflow_&&referenceCountMatches(vp);
                const auto m=calculateImageMetrics(im,ref);const auto t=valid&&prevValid?publication::temporal_residual(im,ref,prev,prevRef):std::numeric_limits<double>::quiet_NaN();
                sequenceOut_<<c.pairId<<','<<METHOD_IDS[c.method]<<','<<c.kernel<<','<<c.ablation<<','<<c.sequence<<','<<f<<','<<hist<<','<<m.rmse<<','<<t<<','<<referenceOverflow_<<','<<valid<<'\n';
                prevValid=valid;prev=std::move(im);prevRef=std::move(ref);
            }
            setCasePose(c,0);historyFrames_=0;phase_=0;
        }
        void stopBenchmark() {
            benchmarkRunning_=false; raw_.close(); summary_.close(); quality_.close();stagesOut_.close();memoryOut_.close();sequenceOut_.close();overdrawOut_.close();workloadOut_.close();ablation_=0;aoMode_=0;aoDebug_=false;transparentMotionOffset_=glm::vec3(0.f);
            {std::ofstream status(output_/"status.txt");status<<"completed_cases="<<caseIndex_<<"\nplanned_cases="<<cases_.size()<<"\ncomplete="<<(caseIndex_==cases_.size())<<"\n";}
            if(!launchOptions_.profile.empty()) glfwSetWindowShouldClose(window(),GLFW_TRUE);
            else restoreSize_=true;
        }
        LaunchOptions launchOptions_;
        std::filesystem::path root_,output_;
        gfx::research::Shader opaqueShader_,patternOpaqueShader_,patternCaptureShader_,patternCoverageShader_,patternDepthCaptureShader_,patternDepthCoverageShader_,patternResolveShader_,patternOrderedShader_,patternBinnedShader_,rawDitherShader_,layeredSupportShader_,deferredLightingShader_,forwardShader_,depthPeelShader_,depthPeelAccumulateShader_,depthPeelResolveShader_,wboitShader_,wboitResolveShader_,layeredWboitShader_,globalRevealShader_,layeredResolveShader_,displayShader_;
        gfx::research::Shader overdrawShader_,ssaoLightingShader_;
        GLuint aoMap_=0;int aoMode_=0;bool aoDebug_=false;float aoStrength_=0.75f,historyAoStrength_=-1.f;
        gfx::research::Shader deferredDitherShader_,deferredDitherFilter_,ablationShader_,stochasticShader_,hybridTailShader_,hybridResolveShader_;
        gfx::research::Framebuffer opaqueGBuffer_,opaqueLit_,layeredSupportTarget_,resultTarget_,referenceTarget_,depthPeelA_,depthPeelB_,depthPeelAccum_;
        gfx::alpha::WboitTarget wboitTarget_;
        gfx::alpha::LayeredWboitTarget layeredWboitTarget_;
        gfx::research::FullscreenTriangle fullscreen_;
        ExperimentGpuTimer gpuTimer_;
        std::array<ExperimentGpuTimer,5> patternTimers_{};
        std::array<double,5> patternStageMs_{};
        bool profileStages_=false;
        GLuint coverageMask_=0,benchmarkQuery_=0,historyTexture_=0;
        int historyFrames_=0,phase_=0;
        std::array<int,9> historyState_{};
        float historyAlpha_=-1.0f;
        glm::mat4 historyVP_{0.0f};
        glm::vec3 historyMotion_{0.0f};
        int coverageWords_=0;
        double lastMs_=0;
        gfx::research::Mesh plane_;
        gfx::research::Mesh card_;
        gfx::research::Mesh sphere_;
        gfx::alpha::TexturedObjScene sponza_;
        gfx::research::Model dragon_;
        gfx::research::Model suzanne_;
        gfx::research::Model teapot_, bunny_;
        bool bunnyLoaded_=false;
        gfx::research::Texture2D curtainTexture_;
        gfx::research::Texture2D foliageTexture_;
        gfx::research::OrbitCamera camera_;
        double cameraLastMouseX_ = 0.0;
        double cameraLastMouseY_ = 0.0;
        bool cameraMouseCaptured_ = false;
        bool cameraResetPressed_ = false;
        glm::vec3 transparentMotionOffset_ = glm::vec3(0.0f);
        int method_=METHOD_PATTERN_BINNED;
        int kernel_=4,alphaMode_=0,lightCount_=12,transparentGeometry_=6,transparentLayers_=4;
        float alpha_=0.55f,wboitDepthExponent_=2.0f,layeredDepthSpan_=12.0f;
        bool showSponza_ = true;
        bool sponzaLoaded_ = false;
        bool dragonLoaded_ = false;
        bool suzanneLoaded_ = false;
        bool teapotLoaded_ = false;
        bool curtainTextureLoaded_ = false;
        bool foliageTextureLoaded_ = false;
        int renderWidth_ = 1600;
        int renderHeight_ = 900;

        std::vector<BenchmarkCase> cases_;
        std::vector<double> samples_;
        std::string referencePair_;
        std::vector<float> cachedReference_,cachedAccum_;
        std::ofstream raw_,summary_,quality_,stagesOut_,memoryOut_,sequenceOut_,overdrawOut_,workloadOut_;
        bool measureOverdraw_=false;
        std::array<GLuint,10> stageQueries_{};std::array<bool,5> stageUsed_{};
        bool recordStages_=false,referenceOverflow_=false,cachedOverflow_=false,cachedReferenceMismatch_=false;
        GLuint peelProbe_=0;int ablation_=0;
        std::size_t caseIndex_=0;
        int warmupLeft_=0;
        bool caseApplied_=false,benchmarkRunning_=false,restoreSize_=false;
    };
    LaunchOptions parseLaunchOptions(int argc,char** argv) {
        LaunchOptions o;
        for(int i=1;i<argc;++i) {
            const std::string_view a(argv[i]);
            if(a=="--gallery")o.galleryWidth=1600;
            else if(a.starts_with("--gallery=")||a.starts_with("--headless-gallery=")){
                o.nullContext=a.starts_with("--headless-gallery=");
                o.galleryWidth=std::stoi(std::string(a.substr(a.find('=')+1)));
                if(o.galleryWidth<320 || o.galleryWidth>7680 || o.galleryWidth%16)
                    throw std::runtime_error("Use --gallery=WIDTH with a multiple of 16 from 320 to 7680");
            }
            else if(a.starts_with("--gallery-out="))o.galleryRoot=std::string(a.substr(14));
            else if(a=="--benchmark-quick") o.profile="quick";
            else if(a=="--benchmark-ssao") o.profile="ssao";
            else if(a=="--benchmark-ssao-preview") o.profile="ssao-preview";
            else if(a=="--benchmark-scenes") o.profile="scenes";
            else if(a=="--benchmark-scenes-preview") o.profile="scenes-preview";
            else if(a=="--benchmark-paper-preview") o.profile="paper-preview";
            else if(a=="--benchmark-paper"||a=="--benchmark-publication"||a=="--benchmark-suite") o.profile="paper";
            else if(a.starts_with("--benchmark-pattern=")) o.profile=a.substr(std::string_view("--benchmark-pattern=").size());
            else if(a.starts_with("--benchmark-experiment=")) o.experimentFilter=std::string(a.substr(std::string_view("--benchmark-experiment=").size()));
            else if(a.starts_with("--benchmark-output=")) o.benchmarkOutput=std::string(a.substr(std::string_view("--benchmark-output=").size()));
            else throw std::runtime_error("Unknown argument: "+std::string(a));
        }
        if(o.galleryWidth && !o.profile.empty())throw std::runtime_error("Use --gallery separately from benchmarks");
        return o;
    }
}
int main(int argc,char** argv) {
    try {
        auto options=parseLaunchOptions(argc,argv);
        if(options.nullContext){
            glfwInitHint(GLFW_PLATFORM,GLFW_PLATFORM_NULL);
            if(!glfwInit())throw std::runtime_error("GLFW Null initialization failed");
            glfwWindowHint(GLFW_CONTEXT_CREATION_API,GLFW_OSMESA_CONTEXT_API);
            glfwWindowHint(GLFW_VISIBLE,GLFW_FALSE);
        }
        return AlphaResearch{std::move(options)}.run();
    } catch (const std::exception& e) {
        std::cerr<<"Alpha: "<<e.what()<<'\n';
        return 1;
    }
}
