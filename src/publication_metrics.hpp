#pragma once
#include <vector>
#include <cmath>
#include <algorithm>
#include <limits>
#include <cstddef>
namespace publication {
struct RegionMetrics { double roi_rmse,edge_rmse,local_ssim,roi_ssim,coverage,ms_ssim; };
inline double nan(){return std::numeric_limits<double>::quiet_NaN();}
inline float display(float x){x=std::max(0.f,x);return x/(1.f+x);} // fixed HDR mapping, no per-image exposure
struct SsimStats {double ssim,cs,roi;};
inline SsimStats ssim(const std::vector<float>& a,const std::vector<float>& b,int w,int h,const std::vector<unsigned char>* mask){
    const size_t n=size_t(w)*h;if(w<11||h<11)return {nan(),nan(),nan()};
    // 11x11 Gaussian sigma 1.5, valid windows, range 1. Separable moment convolution.
    std::vector<float> tmp(n);std::vector<std::vector<float>> moment(5,std::vector<float>(n));
    double k[11],ks=0;for(int i=-5;i<=5;++i){k[i+5]=std::exp(-i*i/4.5);ks+=k[i+5];}for(auto& x:k)x/=ks;
    for(int f=0;f<5;++f){for(int y=0;y<h;++y)for(int x=5;x<w-5;++x){double s=0;for(int i=-5;i<=5;++i){size_t p=size_t(y)*w+x+i;double u=a[p],v=b[p];s+=k[i+5]*(f==0?u:f==1?v:f==2?u*u:f==3?v*v:u*v);}tmp[size_t(y)*w+x]=float(s);}for(int y=5;y<h-5;++y)for(int x=5;x<w-5;++x){double s=0;for(int i=-5;i<=5;++i)s+=k[i+5]*tmp[size_t(y+i)*w+x];moment[f][size_t(y)*w+x]=float(s);}}
    double ss=0,cs=0,sr=0;size_t sn=0,srn=0;for(int y=5;y<h-5;++y)for(int x=5;x<w-5;++x){size_t p=size_t(y)*w+x;double u=moment[0][p],v=moment[1][p],vu=std::max(0.,moment[2][p]-u*u),vv=std::max(0.,moment[3][p]-v*v),cov=moment[4][p]-u*v;double structure=(2*cov+.0009)/(vu+vv+.0009);double s=((2*u*v+.0001)/(u*u+v*v+.0001))*structure;ss+=s;cs+=structure;++sn;if(mask&&(*mask)[p]){sr+=s;++srn;}}
    return {ss/sn,cs/sn,srn?sr/srn:nan()};
}
inline std::vector<float> downsample(const std::vector<float>& a,int w,int h){std::vector<float> out(size_t(w/2)*(h/2));for(int y=0;y<h/2;++y)for(int x=0;x<w/2;++x){size_t p=size_t(2*y)*w+2*x;out[size_t(y)*(w/2)+x]=.25f*(a[p]+a[p+1]+a[p+w]+a[p+w+1]);}return out;}
inline RegionMetrics regions(const std::vector<float>& im,const std::vector<float>& ref,const std::vector<float>& acc,int w,int h) {
    RegionMetrics r{nan(),nan(),nan(),nan(),nan(),nan()};
    const size_t n=size_t(w)*h;if(!n||im.size()!=4*n||ref.size()!=4*n||acc.size()!=4*n)return r;
    std::vector<unsigned char> mask(n),edge(n); double rs=0,es=0;size_t rn=0,en=0;
    for(size_t p=0;p<n;++p)mask[p]=acc[4*p+3]>.001f;
    // Two-pixel band around mask edges and opacity discontinuities; both sides included.
    for(int y=0;y<h;++y)for(int x=0;x<w;++x){size_t p=size_t(y)*w+x;for(int dy=-2;dy<=2&&!edge[p];++dy)for(int dx=-2;dx<=2;++dx){int xx=x+dx,yy=y+dy;if(xx<0||yy<0||xx>=w||yy>=h)continue;size_t q=size_t(yy)*w+xx;if(mask[p]!=mask[q]||std::abs(acc[4*p+3]-acc[4*q+3])>.1f){edge[p]=1;break;}}double e=0;for(int c=0;c<3;++c){double d=im[4*p+c]-ref[4*p+c];e+=d*d;}if(mask[p]){rs+=e;++rn;}if(edge[p]){es+=e;++en;}}
    r.coverage=double(rn)/n;if(rn)r.roi_rmse=std::sqrt(rs/(3*rn));if(en)r.edge_rmse=std::sqrt(es/(3*en));
    std::vector<float> a(n),b(n);
    for(size_t p=0;p<n;++p){auto lum=[&](const std::vector<float>& v){return .2126f*display(v[4*p])+.7152f*display(v[4*p+1])+.0722f*display(v[4*p+2]);};a[p]=lum(im);b[p]=lum(ref);}
    auto first=ssim(a,b,w,h,&mask);r.local_ssim=first.ssim;r.roi_ssim=first.roi;
    if(w>=176&&h>=176){const double weights[]={.0448,.2856,.3001,.2363,.1333};double product=std::pow(std::max(0.,first.cs),weights[0]);
        int cw=w,ch=h;for(int level=1;level<5;++level){a=downsample(a,cw,ch);b=downsample(b,cw,ch);cw/=2;ch/=2;auto v=ssim(a,b,cw,ch,nullptr);product*=std::pow(std::max(0.,level==4?v.ssim:v.cs),weights[level]);}r.ms_ssim=product;}
    return r;
}
inline double temporal_residual(const std::vector<float>& im,const std::vector<float>& ref,const std::vector<float>& prevIm,const std::vector<float>& prevRef){if(im.empty()||im.size()!=ref.size()||im.size()!=prevIm.size()||im.size()!=prevRef.size())return nan();double sq=0;size_t n=0;for(size_t i=0;i<im.size();i+=4)for(int c=0;c<3;++c){double d=(im[i+c]-ref[i+c])-(prevIm[i+c]-prevRef[i+c]);sq+=d*d;++n;}return std::sqrt(sq/n);}
}
