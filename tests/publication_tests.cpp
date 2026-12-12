#include "../src/publication_plan.hpp"
#include "../src/publication_metrics.hpp"
#include <cassert>
#include <iostream>
#include <set>
#include <tuple>
#include <map>
#include <stdexcept>
void check(bool x){if(!x)throw std::runtime_error("publication test failed");}
int main(){using namespace publication;
    auto jobs=plan();auto preview=plan(true);std::set<std::tuple<std::string,int,int,int,int,int,int,int,int,int,int,int,int,int,int>> keys;std::map<std::string,int> exp;long long frames=0;
    for(auto& j:jobs){auto& s=j.scene;auto& v=j.variant;check(keys.insert({s.experiment,s.width,s.height,s.geometry,s.layers,s.alphaMode,s.lights,s.camera,s.sequence,int(s.alpha*1000+.5),int(s.sponza),v.method,v.kernel,v.ablation,j.repeat}).second);check(j.warmup==120&&j.samples==300&&j.repeat<5);check(v.method!=2||v.kernel<=3);check(logical_bpp(v.method,v.kernel)>0);++exp[s.experiment];frames+=j.warmup+j.samples;}
    std::cout<<"jobs="<<jobs.size()<<" preview="<<preview.size()<<" timed_and_warmup_frames="<<frames<<'\n';for(auto& [e,n]:exp)std::cout<<e<<','<<n<<'\n';
    for(auto suite:{scene_plan(false),scene_plan(true),ao_plan(false),ao_plan(true),resolution_detail_plan(false),resolution_detail_plan(true),publication_plan(false),publication_plan(true)}){
        keys.clear();std::set<std::tuple<std::string,int,int,int,int,int,int,int,int,int,int,int,int,int,int,int>> extra;
        for(auto& j:suite){auto& s=j.scene;auto& v=j.variant;check(extra.insert({s.experiment,s.width,s.height,s.geometry,s.layers,s.alphaMode,s.lights,s.camera,s.sequence,int(s.alpha*1000+.5),int(s.sponza),v.method,v.kernel,v.ablation,j.repeat,s.ao}).second);check(s.geometry>=0&&s.geometry<=15);check(s.camera==0&&s.sequence!=2);check(s.ao>=0&&s.ao<=2);check(s.ao==0||v.method<=5);}
        std::cout<<"supplement jobs="<<suite.size()<<'\n';
    }
    const int w=16,h=16;std::vector<float> a(w*h*4,0),b(a),acc(a);for(int y=4;y<12;++y)for(int x=4;x<12;++x)acc[4*(y*w+x)+3]=.5f;
    auto r=regions(a,b,acc,w,h);check(r.roi_rmse==0&&r.edge_rmse==0&&std::abs(r.local_ssim-1)<1e-7&&r.coverage==.25);
    // Put identical errors into all channels in the ROI only: RMSE exactly 1.
    for(size_t p=0;p<acc.size()/4;++p)if(acc[4*p+3]>.001)for(int c=0;c<3;++c)a[4*p+c]=1;
    r=regions(a,b,acc,w,h);check(std::abs(r.roi_rmse-1)<1e-7&&r.roi_ssim<1&&r.local_ssim<1&&r.edge_rmse>0);
    check(std::abs(temporal_residual(a,b,b,b)-.5)<1e-7);check(temporal_residual(a,b,a,b)==0);check(std::isnan(temporal_residual(a,b,{},{})));
    std::fill(acc.begin(),acc.end(),0);r=regions(a,b,acc,w,h);check(std::isnan(r.roi_rmse)&&std::isnan(r.edge_rmse)&&std::isnan(r.roi_ssim));
    {std::vector<float> z(192*192*4,.3f);auto m=regions(z,z,z,192,192);check(std::abs(m.ms_ssim-1)<1e-5);}
    check(logical_bpp(2,3)==76&&logical_bpp(3,3)==84&&logical_bpp(13,0)==98&&logical_bpp(14,0)==36);
    std::cout<<"PASS plan, uniqueness, metrics, temporal, memory\n";
}
