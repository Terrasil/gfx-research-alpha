#version 460 core
in VS_OUT { vec3 worldPosition; vec3 worldNormal; vec2 uv; } v;
layout(binding=3) uniform sampler2D uBaseTexture;
uniform vec3 uBaseColor;
uniform float uRoughness, uAlpha;
uniform int uAlphaMode, uUseBaseTexture, uKernel, uSlotBase, uTwoSidedLayer;
int surfaceSlot() { return uSlotBase + ((uTwoSidedLayer != 0 && !gl_FrontFacing) ? 1 : 0); }
float materialAlpha(vec2 uv, float textureAlpha) {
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
    a *= textureAlpha;
    return clamp(a, 0.0, 1.0);
}

layout(location=0) out vec4 outAlbedoRoughness;
layout(location=1) out vec4 outNormalOpacity;
layout(location=2) out vec4 outPositionValid;
void main() {
    vec2 dx=dFdx(v.uv), dy=dFdy(v.uv);
    int slot=surfaceSlot();
    ivec2 pixel=ivec2(gl_FragCoord.xy);
    if (slot>=uKernel*uKernel || pixel.x%uKernel + (pixel.y%uKernel)*uKernel != slot) discard;
    vec4 texel=uUseBaseTexture!=0?textureGrad(uBaseTexture,v.uv,dx,dy):vec4(1);
    float a=materialAlpha(v.uv,texel.a);
    if(a<=0.001) discard;
    vec3 base=uBaseColor*texel.rgb;
    outAlbedoRoughness=vec4(base,clamp(uRoughness,0.02,1.0));
    outNormalOpacity=vec4(normalize(v.worldNormal)*0.5+0.5,a);
    outPositionValid=vec4(v.worldPosition,1);
}
