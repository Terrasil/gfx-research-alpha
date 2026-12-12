#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <vector>

namespace publication {
// Fixed diagnostic ramp: black (0), blue, cyan, green, yellow, red, magenta (32+).
// Not a hardware quad-invocation counter. Same scale for every capture.
inline std::array<unsigned char,3> overdraw_color(unsigned n) {
    constexpr std::array<unsigned,7> stops{0,1,4,8,16,24,32};
    constexpr std::array<std::array<unsigned char,3>,7> rgb{{{0,0,0},{35,70,240},{0,210,255},{30,220,75},{255,225,0},{255,45,20},{255,30,255}}};
    n=std::min(n,stops.back());
    for(std::size_t i=1;i<stops.size();++i) if(n<=stops[i]) {
        std::array<unsigned char,3> c{};
        for(int k=0;k<3;++k)c[k]=static_cast<unsigned char>((unsigned(rgb[i-1][k])*(stops[i]-n)+unsigned(rgb[i][k])*(n-stops[i-1]))/(stops[i]-stops[i-1]));
        return c;
    }
    return rgb.back();
}
// Portable dependency-free 8-bit RGB PNG encoder (stored DEFLATE blocks).
// Input rows are bottom-up, like OpenGL readback; PNG rows are top-down.
inline bool save_diagnostic_png(const std::filesystem::path& path,int w,int h,const std::vector<unsigned char>& rgb) {
    if(w<=0||h<=0||rgb.size()!=std::size_t(w)*h*3)return false;
    using B=unsigned char;using U=std::uint32_t;
    auto be=[](std::vector<B>& a,U n){for(int s:{24,16,8,0})a.push_back(B(n>>s));};
    std::ofstream out(path,std::ios::binary);if(!out)return false;
    const B signature[]={137,80,78,71,13,10,26,10};out.write(reinterpret_cast<const char*>(signature),8);
    auto chunk=[&](const char* type,const std::vector<B>& data){
        std::vector<B> n;be(n,U(data.size()));out.write(reinterpret_cast<const char*>(n.data()),4);out.write(type,4);
        if(!data.empty())out.write(reinterpret_cast<const char*>(data.data()),std::streamsize(data.size()));
        U crc=0xffffffffu;auto update=[&](B b){crc^=b;for(int j=0;j<8;++j)crc=(crc>>1)^(0xedb88320u & (0u-(crc&1u)));};
        for(int j=0;j<4;++j)update(B(type[j]));for(B b:data)update(b);n.clear();be(n,~crc);out.write(reinterpret_cast<const char*>(n.data()),4);
    };
    std::vector<B> hdr;be(hdr,U(w));be(hdr,U(h));hdr.insert(hdr.end(),{8,2,0,0,0});chunk("IHDR",hdr);
    std::vector<B> scan;scan.reserve(std::size_t(h)*(std::size_t(w)*3+1));
    for(int y=h-1;y>=0;--y){scan.push_back(0);auto begin=rgb.begin()+std::size_t(y)*w*3;scan.insert(scan.end(),begin,begin+std::size_t(w)*3);}
    std::vector<B> deflate{0x78,0x01};U a=1,b=0;
    for(std::size_t p=0;p<scan.size();){const auto len=std::min<std::size_t>(65535,scan.size()-p);const U l=U(len),nl=(~l)&65535u;deflate.insert(deflate.end(),{B(p+len==scan.size()),B(l),B(l>>8),B(nl),B(nl>>8)});for(std::size_t i=p;i<p+len;++i){const B v=scan[i];deflate.push_back(v);a=(a+v)%65521u;b=(b+a)%65521u;}p+=len;}
    be(deflate,(b<<16)|a);chunk("IDAT",deflate);chunk("IEND",{});return out.good();
}
inline std::vector<unsigned char> overdraw_rgb(const std::vector<unsigned>& counts,std::size_t pixels,const std::vector<float>* scene=nullptr){
    std::vector<unsigned char> rgb(pixels*3);
    for(std::size_t i=0;i<pixels;++i){auto c=overdraw_color(counts[i]);for(int k=0;k<3;++k){
        if(!scene){rgb[i*3+k]=c[k];continue;}
        const float x=std::max(0.f,(*scene)[4*i+k]);const float bg=std::pow(x/(1.f+x),1.f/2.2f)*255.f;
        rgb[i*3+k]=static_cast<unsigned char>(std::clamp(counts[i]?(.75f*c[k]+.25f*bg):(.35f*bg),0.f,255.f));
    }}return rgb;
}
}
