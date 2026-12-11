#include <algorithm>
#include <array>
#include <bit>
#include <numeric>
#include <random>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>
using RGB=std::array<double,3>;
struct Layer { RGB color; double opacity,depth; unsigned slot; };
struct Result { RGB color; double opacity; };
void check(bool value) { if(!value) throw std::runtime_error("WPDT reference check failed"); }
bool near(double a,double b) { return std::abs(a-b)<1e-10; }
Result resolve(RGB bg,std::vector<Layer> layers,bool ordered,std::uint64_t mask=~std::uint64_t{0}) {
    if(ordered) std::stable_sort(layers.begin(),layers.end(),[](auto a,auto b){return a.depth<b.depth;});
    RGB sum{}; double trans=1,weight=0;
    for(auto l:layers) {
        if(!(mask&(std::uint64_t{1}<<l.slot)))continue;
        for(int i=0;i<3;++i)sum[i]+=l.color[i]*l.opacity*(ordered?trans:1);
        trans*=1-l.opacity;weight+=l.opacity;
    }
    if(!ordered && weight>0)for(auto& x:sum)x*= (1-trans)/weight;
    for(int i=0;i<3;++i)sum[i]+=bg[i]*trans;
    return {sum,1-trans};
}
int main() {
    for(unsigned n=1;n<=8;++n) {
        std::vector<bool> used(n*n);
        for(unsigned y=0;y<2*n;++y)for(unsigned x=0;x<2*n;++x) {
            unsigned slot=x%n+(y%n)*n; check(slot<n*n); used[slot]=true;
            check(slot==(x+n)%n+((y+n)%n)*n);
        }
        check(std::all_of(used.begin(),used.end(),[](bool v){return v;}));
    }
    RGB bg{0,0,1}; Layer red{{1,0,0},0.5,0.1,1},green{{0,1,0},0.5,0.2,2};
    for(bool ordered:{false,true}) {
        auto empty=resolve(bg,{},ordered);check(empty.color==bg&&near(empty.opacity,0));
        auto single=resolve(bg,{red},ordered);check(near(single.color[0],0.5)&&near(single.color[2],0.5));
        auto result=resolve(bg,{red,green},ordered);check(near(result.opacity,0.75)&&near(result.color[2],0.25));
        check(near(result.color[0],ordered?0.5:0.375));check(near(result.color[1],ordered?0.25:0.375));
        auto reversed=resolve(bg,{green,red},ordered);check(reversed.color==result.color);
        auto masked=resolve(bg,{red,green},ordered,1ull<<2);check(near(masked.color[1],0.5)&&near(masked.color[0],0));
        Layer high=green;high.slot=63;check(near(resolve(bg,{high},ordered,1ull<<63).opacity,0.5));
        red.opacity=1; check(near(resolve(bg,{red},ordered).color[0],1));red.opacity=0.5;
    }
    // Independent check of the fixed-point optical-thickness accumulator.
    for(int count:{1,4,12,24,63}) {
        std::uint32_t q=0; double t=1;
        for(int i=0;i<count;++i) {
            double a=0.01+0.8*((i*7)%17)/16.;
            q+=static_cast<std::uint32_t>(std::llround(-std::log2(1-a)*4096.));
            t*=1-a;
        }
        check(std::abs(std::exp2(-double(q)/4096.)-t)<0.001);
    }
    // A streaming pair of atomic max reductions is equivalent to the two
    // largest distinct keys even with arbitrary invocation order.
    std::mt19937 rng(128);
    for(int trial=0;trial<1000;++trial) {
        std::vector<std::uint32_t> keys;
        for(int i=1;i<=63;++i)keys.push_back(((rng()&0xffffffu)<<6)|std::uint32_t(64-i));
        std::sort(keys.begin(),keys.end(),std::greater<>());
        const auto first=keys[0],second=keys[1];
        std::shuffle(keys.begin(),keys.end(),rng);
        std::uint32_t a=0,b=0;
        for(auto k:keys) {auto old=a;a=std::max(a,k);if(old!=k)b=std::max(b,std::min(old,k));}
        check(a==first&&b==second);
    }
    for(int count=4;count<=63;++count) {
        const int stride=std::max(1,(count&1)?count/2:count/2-((count&3)==0?1:2));
        check(std::gcd(count,stride)==1);
    }
    for(int trial=0;trial<1000;++trial) {
        std::uint64_t mask=(std::uint64_t(rng())<<32)|rng();mask&=~std::uint64_t(1);
        int expected=0;
        for(unsigned id=1;id<=63;++id) if(mask&(std::uint64_t(1)<<id)) {
            auto rank=std::popcount(mask&((std::uint64_t(1)<<id)-1));check(rank==expected++);
        }
    }
    std::cout<<"WPDT math: all checks passed (kernels 1-8, blend, transmittance, mask, permutation, slot 63, optical thickness, top-two depth keys, coprime rank permutation).\n";
}
