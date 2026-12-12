#pragma once
#include <vector>
#include <string>
#include <algorithm>
#include <random>
#include <cstdint>
#include <utility>

namespace publication {
struct Scene { std::string experiment; int width=1280,height=720,geometry=6,layers=8,alphaMode=0,lights=64,camera=0,sequence=0; float alpha=.55f; bool sponza=true, capture=false; int ao=0; };
struct Variant { int method,kernel,ablation=0; };
struct Job { Scene scene; Variant variant; int repeat,warmup,samples; };
// Method numbers match the original application's enum; checked at integration.
inline std::vector<Job> plan(bool preview=false) {
    std::vector<Job> out;
    auto main=std::vector<Variant>{{0,3},{2,3},{4,3},{6,0},{7,0},{9,0},{13,0},{14,0},{15,0},{16,0},{17,0}};
    auto add=[&](Scene s, std::vector<Variant> methods) {
        if(preview){s.width=320;s.height=240;s.capture=false;}
        for(int repeat=0;repeat<(preview?1:5);++repeat) {
            // Fixed seed; paired methods run in a randomized order to reduce thermal drift.
            std::mt19937 rng(0x728aU+unsigned(out.size())+unsigned(repeat));
            std::shuffle(methods.begin(),methods.end(),rng);
            for(auto v:methods) out.push_back({s,v,repeat,preview?4:120,preview?5:300});
        }
    };
    for(int l:{1,2,4,8,16,24}) {Scene s{"E1-depth"};s.layers=l;s.capture=l==8||l==24;auto m=main;m.push_back({11,0});add(s,m);}
    for(int l:{1,8,16,32,64,128,256}) {Scene s{"E2-light"};s.lights=l;s.layers=24;add(s,main);}
    for(auto res:std::vector<std::pair<int,int>>{{1280,720},{1920,1080},{2560,1440},{3840,2160}}) {Scene s{"E3-resolution"};s.width=res.first;s.height=res.second;s.layers=24;add(s,main);}
    for(float a:{.05f,.15f,.30f,.50f,.55f,.70f,.85f,.95f}) {Scene s{"E4-opacity"};s.alpha=a;s.layers=24;s.capture=a==.15f||a==.55f;add(s,main);}
    for(int g=0;g<7;++g) for(int a=0;a<4;++a) {if(g==2&&a!=2)continue;Scene s{"E5-spatial"};s.geometry=g;s.alphaMode=a;s.layers=g==6?8:0;s.capture=a==2;add(s,main);}
    for(int g:{7,8})for(int a:{0,3}) {Scene s{"E5-spatial"};s.geometry=g;s.layers=24;s.alphaMode=a;s.capture=true;add(s,main);}
    for(bool background:{false,true}) {Scene s{"E5-background"};s.sponza=background;s.geometry=5;s.layers=0;add(s,main);}
    for(int n:{2,3,4,5,8}) {Scene s{"E5-kernel"};s.layers=24;std::vector<Variant> v{{0,n},{4,n}};if(n<=3)v.push_back({2,n});add(s,v);}
    for(int seq:{1,3}) {Scene s{"E6-temporal"};s.width=640;s.height=360;s.layers=24;s.sequence=seq;add(s,{{0,3},{1,3},{2,3},{3,3},{4,3},{5,3},{6,0},{9,0},{13,0},{15,0},{17,0}});}
    for(float a:{.15f,.55f,.85f}) {Scene s{"E9-ablation"};s.layers=24;s.alpha=a;add(s,{{2,3},{2,3,1},{2,3,2},{2,3,3},{2,3,4},{2,3,5}});}
    if(preview) { // A small end-to-end smoke subset, one scene per experiment; preserve all variants in it.
        std::vector<Job> small; std::vector<std::string> seen;
        for(auto& j:out) {auto it=std::find(seen.begin(),seen.end(),j.scene.experiment); if(it==seen.end()) {seen.push_back(j.scene.experiment); small.push_back(j);} }
        // Explicitly include every new baseline and all ablation variants on one scene.
        Scene s{"preview-variants"};s.width=320;s.height=240;s.layers=4;s.sponza=true;
        for(auto v:std::vector<Variant>{{0,3},{1,3},{2,3},{3,3},{4,3},{5,3},{6,0},{7,0},{9,0},{10,0},{12,0},{13,0},{14,0},{15,0},{16,0},{17,0},{2,3,1},{2,3,2},{2,3,3},{2,3,4},{2,3,5},{11,0}})small.push_back({s,v,0,4,5});
        return small;
    }
    return out;
}
// Complex translucent geometry, overdraw and forward sorting validation.
inline std::vector<Job> scene_plan(bool preview=false) {
    std::vector<Job> out;
    const std::vector<Variant> methods={{0,3},{2,3},{3,3},{4,4},{5,4},{6,0},{7,0},{9,0},{13,0}};
    auto add=[&](Scene s,std::vector<Variant> v){
        if(preview){s.width=640;s.height=360;s.capture=true;}
        for(int repeat=0;repeat<(preview?1:5);++repeat){
            std::mt19937 rng(0xa32fU+unsigned(out.size())+unsigned(repeat));
            std::shuffle(v.begin(),v.end(),rng);
            for(auto m:v)out.push_back({s,m,repeat,preview?4:120,preview?5:300});
        }
    };
    for(int g=9;g<=14;++g){
        for(float a:{.139f,.55f})for(int lights:{64,256}){
            if(preview&&(a!=.139f||lights!=256))continue;
            Scene s{"E11-objects"};s.geometry=g;s.layers=(g==12||g==13)?24:0;s.alpha=a;s.lights=lights;s.capture=lights==256;add(s,methods);
        }
    }
    if(!preview)for(int g:{12,13})for(int layers:{4,8,16}){
        Scene s{"E12-overdraw"};s.geometry=g;s.layers=layers;s.alpha=.139f;s.lights=256;s.capture=layers==8;add(s,methods);
    }
    for(int cam:{0}){
        if(preview&&cam!=0)continue;
        Scene s{"E13-sort-check"};s.geometry=15;s.layers=3;s.camera=cam;s.alpha=.55f;s.capture=true;
        add(s,{{9,0},{6,0},{4,4}});
    }
    return out;
}
// Separate SSAO compatibility study; only WPDT methods, no AO-on quality reference.
inline std::vector<Job> ao_plan(bool preview=false){
    std::vector<Job> out;
    for(int g:{9,10,12,13})for(float alpha:{.139f,.55f}){
        if(preview&&(g!=9||alpha!=.139f))continue;
        Scene s{"E14-ssao"};s.geometry=g;s.layers=(g>=12?24:0);s.alpha=alpha;s.lights=64;s.capture=true;
        if(preview){s.width=640;s.height=360;}
        for(int repeat=0;repeat<(preview?1:5);++repeat){
            std::vector<Job> block;
            for(int ao=0;ao<3;++ao)for(auto m:std::vector<Variant>{{2,3},{4,4},{5,4}}){s.ao=ao;block.push_back({s,m,repeat,preview?4:120,preview?5:300});}
            std::mt19937 rng(0x5a0U+unsigned(out.size()));std::shuffle(block.begin(),block.end(),rng);out.insert(out.end(),block.begin(),block.end());
        }
    }return out;
}
// One publication suite: central fixed camera, no repeated baseline jobs.
// E15 adds paired resolution sweeps for the preferred 4x4 Binned variants.
inline std::vector<Job> resolution_detail_plan(bool preview=false) {
    std::vector<Job> out;
    const std::vector<Variant> methods={{0,3},{2,3},{3,3},{4,4},{5,4},{6,0},{7,0},{9,0}};
    for(int g:{6,9,12,13})for(auto res:std::vector<std::pair<int,int>>{{1280,720},{1920,1080},{2560,1440},{3840,2160}}) {
        if(preview && (g!=6||res.first!=1280))continue;
        Scene s{"E15-resolution-detail"};s.geometry=g;s.width=res.first;s.height=res.second;
        s.layers=(g==9?0:24);s.alpha=.139f;s.lights=256;s.capture=res.first==1280||res.first==3840;
        if(preview){s.width=640;s.height=360;s.capture=false;}
        for(int repeat=0;repeat<(preview?1:5);++repeat){
            auto v=methods;std::mt19937 rng(0xc015U+unsigned(out.size())+unsigned(repeat));
            std::shuffle(v.begin(),v.end(),rng);
            for(auto m:v)out.push_back({s,m,repeat,preview?4:120,preview?5:300});
        }
    }
    return out;
}
inline std::vector<Job> publication_plan(bool preview=false) {
    auto out=plan(preview);
    for(auto supplement:{scene_plan(preview),ao_plan(preview),resolution_detail_plan(preview)})
        out.insert(out.end(),supplement.begin(),supplement.end());
    return out;
}
inline int logical_bpp(int method,int kernel) {
    // All active render targets in current implementation; not physical VRAM.
    // Common: G-buffer 28 + lit 8 + result 20. Reference uses 2x12 + accum8 + output8 instead of result.
    if(method==11) return 28+8+24+8+8;
    if(method>=0&&method<=5) return 56+(kernel>1?((method==2||method==3)?20:12):0)+((method&1)&&kernel>1?8:0);
    if(method==6)return 56+10;
    if(method==7)return 56+12+82;
    if(method==13)return 56+24+8+10;
    if(method==14||method==15)return 36;
    if(method==16||method==17)return 52;
    return 56;
}
}
