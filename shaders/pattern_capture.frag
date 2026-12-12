#version 460 core
const bool VISIBILITY=false;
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
// Compare this fragment's rank directly; two popcounts instead of iterating set bits.
bool rankMatches(uvec2 bits,int slot,int rank) {
    uint bit=1u<<uint(slot&31);
    uint word=bits[slot>>5];
    int r=bitCount(word&(bit-1u))+(slot>=32?bitCount(bits.x):0);
    return (word&bit)!=0u && r==rank;
}
uint hashTile(uvec2 p) {
    uint h=p.x*0x9e3779b9u+p.y*0x85ebca6bu; h^=h>>16; h*=0x7feb352du; h^=h>>15; return h;
}
int keyID(uint key) { return key==0u?0:64-int(key&63u); }
uint depthKey(int slot) {
    return ((16777215u-min(uint(gl_FragCoord.z*16777215.0),16777215u))<<6)|uint(64-slot);
}
uint hash32(uint x) { x^=x>>16; x*=0x7feb352du; x^=x>>15; x*=0x846ca68bu; return x^(x>>16); }
float uniform01(uint x) {return float(hash32(x)>>8)*(1.0/16777216.0);}
// Small, locally adaptive role pattern. Every cell contains a background
// position and depth anchors; overflow changes the distribution, not the draw list.
int visibilityPhase(ivec2 p,int n) {
    int cells=n*n;
    return ((p.x%n+(p.y%n)*n)*(n==2?3:5)+int(hashTile(uvec2(p/n))%uint(cells))+uPhase%cells)%cells;
}
int frontSlots(int n,int count) {return n==2?1:(count<=5?2:(count<=8?1:3));}
int secondSlots(int n,int count) {return n==2?1:(count<=4?2:(count<=8?1:2));}
int visibilityRole(int phase,int n,int count) {
    if(count==1) return phase%2;
    if(phase==0) return 0;
    if(count==2) return 1+((phase-1)%2);
    if(phase<=frontSlots(n,count)) return 1;
    if(phase<=frontSlots(n,count)+secondSlots(n,count)) return 2;
    return 3;
}
int frontIDAt(ivec2 p,ivec2 size) {
    if(any(lessThan(p,ivec2(0)))||any(greaterThanEqual(p,size))) return 0;
    return keyID(texelFetch(uCoverage,ivec3(p,3),0).r);
}
void main() {
    vec2 dx=dFdx(v.uv), dy=dFdy(v.uv);
    int slot=surfaceSlot();
    ivec2 pixel=ivec2(gl_FragCoord.xy);
    if(slot<=0 || slot>=64 || uKernel<=1) discard;
    uvec2 bits=uvec2(texelFetch(uCoverage,ivec3(pixel,0),0).r,texelFetch(uCoverage,ivec3(pixel,1),0).r);
    int count=bitCount(bits.x)+bitCount(bits.y);
    if(count==0) discard;
    if(VISIBILITY) {
        uint k0=texelFetch(uCoverage,ivec3(pixel,3),0).r;
        int id0=keyID(k0);
        int n=min(min(uKernel,3),sideForCount(count));
        int phase=visibilityPhase(pixel,n);
        int role=visibilityRole(phase,n,count);
        // Rescue one-pixel-wide front silhouettes, not every ordinary edge.
        if(role!=1 && slot==id0) {
            ivec2 size=textureSize(uCoverage,0).xy;
            bool thin=(frontIDAt(pixel+ivec2(-1,0),size)!=id0 && frontIDAt(pixel+ivec2(1,0),size)!=id0)
                   || (frontIDAt(pixel+ivec2(0,-1),size)!=id0 && frontIDAt(pixel+ivec2(0,1),size)!=id0);
            if(thin) role=1;
        }
        uint key=depthKey(slot);
        if(role==0 || (role==1 && key!=k0)) discard;
        if(role>=2) {
            uint k1=texelFetch(uCoverage,ivec3(pixel,4),0).r;
            if(role==2 && key!=k1) discard;
            if(role==3 && (key==k0 || key==k1)) discard;
            if(role==3 && count<=n*n-1) {
                int id1=keyID(k1);
                uvec2 rest=bits;
                rest[id0>>5]&=~(1u<<uint(id0&31));
                if(id1>0) rest[id1>>5]&=~(1u<<uint(id1&31));
                int rank=(phase-1-frontSlots(n,count)-secondSlots(n,count))%(count-2);
                if(!rankMatches(rest,slot,rank)) discard;
            }
        }
        vec4 texel=uUseBaseTexture!=0?textureGrad(uBaseTexture,v.uv,dx,dy):vec4(1);
        float a=materialAlpha(v.uv,texel.a);
        if(a<=0.001) discard;
        // Tail samples use stochastic alpha acceptance and the ordinary depth
        // test. Their conditional distribution is front-to-back visibility.
        if(role==3 && count>n*n-1) {
            uint seed=uint(pixel.x)*0x9e3779b9u^uint(pixel.y)*0x85ebca6bu^uint(slot)*0xc2b2ae35u^uint(uPhase)*0x27d4eb2du;
            if(uniform01(seed)>=a) discard;
        }
        outAlbedoRoughness=vec4(uBaseColor*texel.rgb,clamp(uRoughness,0.02,1.0));
        outNormalOpacity=vec4(normalize(v.worldNormal)*0.5+0.5,a);
        outPositionValid=vec4(v.worldPosition,float(slot+1+64*role));
        return;
    }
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
        // A stride close to half the count, coprime by construction.
        int stride=(count&1)!=0?count/2:count/2-((count&3)==0?1:2);
        rank=(rank*max(stride,1)+int(hashTile(uvec2(tile))%uint(count))+uPhase%count)%count;
    }
    if(!rankMatches(bits,slot,rank)) discard;
    vec4 texel=uUseBaseTexture!=0?textureGrad(uBaseTexture,v.uv,dx,dy):vec4(1);
    float a=materialAlpha(v.uv,texel.a);
    if(a<=0.001) discard;
    vec3 base=uBaseColor*texel.rgb;
    outAlbedoRoughness=vec4(base,clamp(uRoughness,0.02,1.0));
    outNormalOpacity=vec4(normalize(v.worldNormal)*0.5+0.5,a);
    outPositionValid=vec4(v.worldPosition,float(slot+1));
}
