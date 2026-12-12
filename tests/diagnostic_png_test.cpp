#include "../src/overdraw_preview.hpp"
#include <stdexcept>
#include <iostream>
int main(int argc,char** argv){
    using namespace publication;
    if(overdraw_color(0)!=std::array<unsigned char,3>{0,0,0}||overdraw_color(1)==overdraw_color(4)||overdraw_color(32)!=overdraw_color(100))return 1;
    constexpr int w=256,h=128;
    std::vector<unsigned> counts(w*h);
    for(int y=0;y<h;++y)for(int x=0;x<w;++x)counts[y*w+x]=y==0?1:y==h-1?32:unsigned(x/8);
    const auto rgb=overdraw_rgb(counts,counts.size());
    const auto out=argc>1?std::filesystem::path(argv[1]):std::filesystem::temp_directory_path()/"alpha_diagnostic_png_test.png";
    if(!save_diagnostic_png(out,w,h,rgb))return 1;
    std::cout<<"PASS fixed overdraw palette and PNG output: "<<out<<'\n';
    if(argc==1)std::filesystem::remove(out);
}
