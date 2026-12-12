#version 460 core
const bool VISIBILITY=true;
in VS_OUT { vec3 worldPosition; vec3 worldNormal; vec2 uv; } v;
layout(binding=3) uniform sampler2D uBaseTexture;
uniform vec3 uBaseColor;
uniform float uRoughness, uAlpha;
uniform int uAlphaMode, uUseBaseTexture, uKernel, uSlotBase, uTwoSidedLayer;
int surfaceSlot() { return uSlotBase + ((uTwoSidedLayer != 0 && !gl_FrontFacing) ? 1 : 0); }
float materialAlpha(vec2 uv) {
    float a = uAlpha;
    if (uAlphaMode == 1) a *= mix(0.08, 1.0, uv.x);
    else if (uAlphaMode == 2) {
        vec2 p = uv * 2.0 - 1.0;
        float body = 1.0 - smoothstep(0.62, 0.82, length(vec2(p.x * 0.78, p.y)));
        float veins = 0.76 + 0.24 * sin((p.x + p.y) * 48.0);
        a *= body * veins;
    } else if (uAlphaMode == 3) {
        float cells = 0.55 + 0.45 * sin(uv.x * 18.0) * sin(uv.y * 22.0);
        a *= cells;
    } else if (uAlphaMode == 4) {
        vec2 p = uv * 2.0 - 1.0;
        float envelope = 1.0 - smoothstep(0.10, 1.0, length(p));
        float density = 0.72 + 0.28 * sin(p.x*7.0 + sin(p.y*4.0))*cos(p.y*6.0 - p.x*2.0);
        a *= envelope * density;
    }
    if (uUseBaseTexture != 0) a *= texture(uBaseTexture, uv).a;
    return clamp(a, 0.0, 1.0);
}

// Exact full-resolution membership and optical thickness, before dither capture.
// A surface ID represents one depth intersection (sphere front/back separate).
layout(early_fragment_tests) in;
layout(r32ui,binding=0) coherent uniform uimage2DArray uCoverage;
void main() {
    int slot=surfaceSlot();
    float a=materialAlpha(v.uv);
    if(slot<=0 || slot>=64 || a<=0.001) discard;
    ivec2 p=ivec2(gl_FragCoord.xy);
    imageAtomicOr(uCoverage,ivec3(p,slot>>5),1u<<uint(slot&31));
    // Fixed point base-2 optical thickness, addition = multiplication of transmittance.
    uint q=a>=1.0 ? 16777216u : uint(round(-log2(max(1.0-a,1e-8))*4096.0));
    imageAtomicAdd(uCoverage,ivec3(p,2),q);
    // Two nearest distinct depth keys, without sorting or per-layer storage.
    // Atomic max returns the previous maximum. The smaller of the two is
    // a candidate for the second maximum, independent of invocation order.
    if(VISIBILITY) {
        uint depth=min(uint(gl_FragCoord.z*16777215.0),16777215u);
        uint key=((16777215u-depth)<<6)|uint(64-slot);
        uint previous=imageAtomicMax(uCoverage,ivec3(p,3),key);
        uint runner=min(previous,key);
        if(previous!=key && runner!=0u)
            imageAtomicMax(uCoverage,ivec3(p,4),runner);
    }
}
