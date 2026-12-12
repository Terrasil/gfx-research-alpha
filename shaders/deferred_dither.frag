#version 460 core
in VS_OUT {vec3 worldPosition;vec3 worldNormal;vec2 uv;} v;
layout(location=0) out vec4 outAlbedoRoughness;
layout(location=1) out vec4 outNormalOpacity;
layout(location=2) out vec4 outPositionValid;
layout(binding=3) uniform sampler2D uBaseTexture;
uniform vec3 uBaseColor;
uniform float uRoughness,uAlpha;
uniform int uAlphaMode,uUseBaseTexture,uStochastic;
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

void main(){
    ivec2 pixel=ivec2(gl_FragCoord.xy);float alpha=materialAlpha(v.uv);float threshold;
    if(uStochastic!=0){uint h=uint(pixel.x)*0x9e3779b9u ^ uint(pixel.y)*0x85ebca6bu ^ uSurfaceId*0xc2b2ae35u ^ (gl_FrontFacing?0u:0x27d4eb2du);h^=h>>16;h*=0x7feb352du;h^=h>>15;h*=0x846ca68bu;h^=h>>16;threshold=float(h>>8)*(1.0/16777216.0);}
    else{const int bayer[16]=int[16](0,8,2,10,12,4,14,6,3,11,1,9,15,7,13,5);ivec2 q=(pixel+ivec2(int(uSurfaceId&3u),int((uSurfaceId>>2u)&3u)))&ivec2(3);threshold=(float(bayer[q.y*4+q.x])+0.5)/16.0;}
    if(alpha<=threshold)discard;
    vec3 base=uBaseColor*(uUseBaseTexture!=0?texture(uBaseTexture,v.uv).rgb:vec3(1));
    outAlbedoRoughness=vec4(base,clamp(uRoughness,.02,1.));outNormalOpacity=vec4(normalize(v.worldNormal)*.5+.5,1.);outPositionValid=vec4(v.worldPosition,1.);
}
