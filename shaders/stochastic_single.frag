#version 460 core

in VS_OUT {
    vec3 worldPosition;
    vec3 worldNormal;
    vec2 uv;
} v;

layout(location = 0) out vec4 outColor;
layout(location = 1) out vec4 outAlphaMeta;
layout(binding = 0) uniform sampler2D uOpaqueDepth;
layout(binding = 3) uniform sampler2D uBaseTexture;

uniform vec3 uEye;
uniform vec3 uBaseColor;
uniform float uRoughness;
uniform float uAlpha;
uniform int uAlphaMode;
uniform int uLightCount;
uniform int uUseBaseTexture;
uniform uint uSurfaceId;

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

vec3 lightPosition(int i) {
    float fi = float(i);
    float a = fi * 2.39996323;
    float ring = 2.8 + float(i % 7) * 0.72;
    return vec3(cos(a) * ring, 1.2 + float(i % 5) * 0.64, sin(a) * ring - 1.2);
}

vec3 lightColor(int i) {
    float fi = float(i);
    return 0.65 + 0.35 * vec3(
        0.5 + 0.5 * sin(fi * 1.71 + 0.2),
        0.5 + 0.5 * sin(fi * 1.13 + 2.1),
        0.5 + 0.5 * sin(fi * 0.91 + 4.0)
    );
}

vec3 shade(vec3 albedo, vec3 normal, vec3 worldPosition, float roughness) {
    vec3 N = normalize(normal);
    vec3 V = normalize(uEye - worldPosition);
    vec3 result = albedo * 0.028;
    for (int i = 0; i < uLightCount; ++i) {
        vec3 toLight = lightPosition(i) - worldPosition;
        float distanceSquared = max(dot(toLight, toLight), 0.05);
        vec3 L = toLight * inversesqrt(distanceSquared);
        float ndotl = max(dot(N, L), 0.0);
        vec3 H = normalize(L + V);
        float exponent = mix(96.0, 8.0, roughness);
        float specular = pow(max(dot(N, H), 0.0), exponent) * mix(0.55, 0.08, roughness);
        float attenuation = (4.5 / sqrt(float(max(uLightCount, 1)))) / (1.0 + 0.28 * distanceSquared);
        vec3 radiance = lightColor(i) * attenuation;
        result += albedo * radiance * ndotl + radiance * specular;
    }
    return result;
}

void main() {
    ivec2 pixel = ivec2(gl_FragCoord.xy);
    if (gl_FragCoord.z >= texelFetch(uOpaqueDepth, pixel, 0).r - 1e-7) discard;
    float alpha = materialAlpha(v.uv);
    uint h=uint(pixel.x)*0x9e3779b9u ^ uint(pixel.y)*0x85ebca6bu ^ uSurfaceId*0xc2b2ae35u ^ (gl_FrontFacing?0u:0x27d4eb2du);
    h^=h>>16; h*=0x7feb352du; h^=h>>15; h*=0x846ca68bu; h^=h>>16;
    if(alpha <= float(h>>8)*(1.0/16777216.0)) discard;
    vec3 base = uBaseColor * (uUseBaseTexture != 0 ? texture(uBaseTexture, v.uv).rgb : vec3(1.0));
    outColor = vec4(shade(base, normalize(v.worldNormal), v.worldPosition, uRoughness), 1.0);
    outAlphaMeta = vec4(1.0, 1.0, 1.0, 1.0);
}
