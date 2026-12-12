#version 460 core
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

// Early depth test against opaque geometry, depth writes disabled by host.
layout(early_fragment_tests) in;
layout(r32ui,binding=0) uniform uimage2DArray uCoverage;
void main() {
    int slot=surfaceSlot();
    if(slot>=uKernel*uKernel || materialAlpha(v.uv)<=0.001) discard;
    imageAtomicOr(uCoverage,ivec3(ivec2(gl_FragCoord.xy),slot>>5),1u<<uint(slot&31));
}
