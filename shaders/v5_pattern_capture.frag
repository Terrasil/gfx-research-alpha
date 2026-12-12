#version 460 core
in VS_OUT { vec3 worldPosition; vec3 worldNormal; vec2 uv; } v;
layout(binding=3) uniform sampler2D uBaseTexture;
uniform vec3 uBaseColor;
uniform float uRoughness, uAlpha;
uniform int uAlphaMode, uUseBaseTexture, uKernel, uSlotBase, uTwoSidedLayer, uPhase;
layout(binding=4) uniform usampler2DArray uCoverage;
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
// Reduce the pattern locally when fewer layers are present. No global slot ownership.
int sideForCount(int c) { return c<4?2:c<9?3:c<16?4:c<25?5:c<36?6:c<49?7:8; }
int selectRank(uvec2 bits,int rank) {
    int lo=bitCount(bits.x); uint word=bits.x; int base=0;
    if(rank>=lo) { rank-=lo; word=bits.y; base=32; }
    for(int k=0;k<rank;++k) word&=word-1u;
    return base+findLSB(word);
}
uint hashTile(uvec2 p) {
    uint h=p.x*0x9e3779b9u+p.y*0x85ebca6bu; h^=h>>16; h*=0x7feb352du; h^=h>>15; return h;
}
void main() {
    vec2 dx=dFdx(v.uv), dy=dFdy(v.uv);
    int slot=surfaceSlot();
    ivec2 pixel=ivec2(gl_FragCoord.xy);
    if(slot<=0 || slot>=64 || uKernel<=1) discard;
    uvec2 bits=uvec2(texelFetch(uCoverage,ivec3(pixel,0),0).r,texelFetch(uCoverage,ivec3(pixel,1),0).r);
    int count=bitCount(bits.x)+bitCount(bits.y);
    if(count==0) discard;
    int n=min(uKernel,sideForCount(count));
    int cap=n*n-1;
    ivec2 tile=pixel/n;
    // One background sample per tile minimum in uniform-coverage interiors.
    // Shift the phase between temporal frames; rotate ranks across tiles on overflow.
    int phase=(pixel.x%n+(pixel.y%n)*n+uPhase%(n*n))%(n*n);
    bool spare=phase==0 || (count<=cap && phase>count);
    // Thin/silhouette rescue: spend an otherwise opaque sample when an adjacent
    // pixel is known to be opaque-only. Avoid losing a one-pixel feature solely
    // because it misses the pattern. All coverage tests precede material shading.
    if(spare) {
        ivec2 size=textureSize(uCoverage,0).xy;
        bool edge=false;
        const ivec2 offsets[4]=ivec2[4](ivec2(-1,0),ivec2(1,0),ivec2(0,-1),ivec2(0,1));
        for(int i=0;i<4;++i) {
            ivec2 q=pixel+offsets[i];
            if(any(lessThan(q,ivec2(0)))||any(greaterThanEqual(q,size))) continue;
            if((texelFetch(uCoverage,ivec3(q,0),0).r|texelFetch(uCoverage,ivec3(q,1),0).r)==0u) {edge=true;break;}
        }
        if(!edge) discard;
        phase=1+int(hashTile(uvec2(pixel))%uint(min(count,cap)));
    }
    int rank=phase-1;
    if(count<=cap) {
        if(rank>=count) discard; // unused slots retain full-resolution opaque data
        if(uPhase!=0) rank=(rank+uPhase/n)%count;
    } else {
        rank=(rank+int(hashTile(uvec2(tile))%uint(count))+uPhase%count)%count;
    }
    if(selectRank(bits,rank)!=slot) discard;
    vec4 texel=uUseBaseTexture!=0?textureGrad(uBaseTexture,v.uv,dx,dy):vec4(1);
    float a=materialAlpha(v.uv,texel.a);
    if(a<=0.001) discard;
    vec3 base=uBaseColor*texel.rgb;
    outAlbedoRoughness=vec4(base,clamp(uRoughness,0.02,1.0));
    outNormalOpacity=vec4(normalize(v.worldNormal)*0.5+0.5,a);
    outPositionValid=vec4(v.worldPosition,float(slot+1));
}
