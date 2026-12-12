#version 460 core

in vec2 vUv;
layout(location = 0) out vec4 outColor;
layout(binding = 0) uniform sampler2D uImage;
uniform int uToneMap;
layout(binding=1) uniform sampler2D uAoMask;
uniform int uAoDebug;

vec3 tonemap(vec3 x) {
    x = max(x, vec3(0.0));
    return pow(x / (1.0 + x), vec3(1.0 / 2.2));
}

void main() {
    if(uAoDebug!=0){outColor=vec4(vec3(texture(uAoMask,vUv).r),1.0);return;}
    vec3 c = texture(uImage, vUv).rgb;
    outColor = vec4(uToneMap != 0 ? tonemap(c) : c, 1.0);
}
