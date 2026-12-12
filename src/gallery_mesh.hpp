#pragma once
#include <gfx/research/mesh.hpp>
#include <glm/ext/matrix_transform.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace figures {
using V=glm::vec3;
using Mesh=gfx::research::Mesh;
constexpr float tau=6.28318530718f;
constexpr int iris=16, mountains=17, sheets=12, petals=24;
inline bool isFigure(int scene){return scene==iris||scene==mountains;}
inline glm::mat4 pose(V p,V size,float angle=0.f){
    auto m=glm::translate(glm::mat4(1.f),p);
    return glm::scale(glm::rotate(m,angle,V(1,0,0)),size);
}
// A physical sheet facing +X. Each strip has a single intersection per
// camera ray and a fixed surface slot, including at the silhouette.
template<class Point>
Mesh strip(int count,Point point){
    std::vector<gfx::research::Vertex> v;
    std::vector<std::uint32_t> indices;
    for(int i=0;i<=count;++i){
        float t=float(i)/count;
        for(int edge=0;edge<2;++edge)
            v.push_back({point(t,float(edge)),{1,0,0},{t,float(edge)}});
        if(i){
            const auto a=std::uint32_t(2*i-2);
            indices.insert(indices.end(),{a,a+2,a+1,a+1,a+2,a+3});
        }
    }
    return Mesh(v,indices);
}
inline Mesh petal(){
    return strip(96,[](float t,float side){
        float k=std::max(0.f,std::sin(3.14159265f*t));
        float w=.001f+.36f*std::pow(k,.76f)*(.66f+.56f*t);
        return V{0,t-.5f,(2*side-1)*w+.10f*k};
    });
}
inline Mesh ridge(int layer){
    return strip(384,[=](float t,float side){
        float x=t*2-1, k=float(layer);
        float y=.98f-.081f*k+.098f*std::sin(x*4.8f+k*2.7f)+.048f*std::sin(x*11.f-k*1.72f)
                +.018f*std::cos(x*29.f+k)+.008f*std::sin(x*76.8f-k);
        if(layer>=7){
            float v=std::abs(std::remainder(33.f*t+.41f*k,1.f));
            float tree=std::max(0.f,1.f-v*2.7f)*(.045f+.14f*std::abs(std::cos(std::floor(33.f*t+.41f*k+.5f)*3.49f)));
            y+=tree;
        }
        // Parameter runs along -Z so both triangles face the viewer.
        return V{0,-.52f+side*(.52f+y),-x*1.53f};
    });
}
struct Installation {
    Mesh leaf,block;
    std::array<Mesh,sheets> ridges;
    void create(){
        leaf=petal();
        for(int i=0;i<sheets;++i) ridges[i]=ridge(i);
    }
    template<class Draw> void pedestal(int scene,const Mesh& sphere,Draw draw) const{
        const V brass{.76f,.364f,.06f}, dark{.008f,.017f,.029f}, rock{.062f,.052f,.055f};
        const bool flower=scene==iris;
        float w=flower?1.52f:3.34f;
        draw(block,pose({1.33f,.1f,0},{.95f,.20f,w}),rock);
        draw(block,pose({1.33f,.229f,0},{.91f,.058f,w-.06f}),brass);
        draw(block,pose({1.33f,.302f,0},{.84f,.088f,w-.12f}),dark);
        if(flower){
            draw(block,pose({1.23f,.906f,0},{.067f,1.12f,.067f}),brass);
            // Slender outer brass hoop and a small hub secure the blades.
            for(int i=0;i<96;++i){
                float a=tau*i/96.f;
                draw(block,pose({1.28f,1.51f+1.059f*std::cos(a),1.059f*std::sin(a)},
                            {.033f,.020f,.071f},a),brass);
            }
            draw(sphere,pose({1.63f,1.51f,0},{.048f,.104f,.104f}),brass);
            draw(sphere,pose({1.669f,1.51f,0},{.021f,.064f,.064f}),dark);
        }else{
            for(float side:{-1.f,1.f}){
                draw(block,pose({1.31f,1.286f,side*1.559f},{.79f,1.88f,.076f}),dark);
                draw(block,pose({1.712f,1.286f,side*1.555f},{.017f,1.88f,.017f}),brass);
            }
            draw(block,pose({1.31f,2.25f,0},{.79f,.068f,3.20f}),dark);
            draw(block,pose({1.31f,2.292f,0},{.81f,.027f,3.23f}),brass);
            draw(sphere,pose({.923f,1.835f,-.58f},{.028f,.249f,.249f}),V{1.f,.41f,.038f});
            draw(block,pose({.91f,2.14f,-.58f},{.012f,.165f,.012f}),brass);
        }
    }
    template<class Draw> void panes(int scene, Draw draw) const{
        if(scene==iris){
            const V colors[]={{.002f,.174f,.75f},{.001f,.63f,.50f},{.022f,.036f,.49f},
                              {.89f,.079f,.005f},{1.f,.59f,.03f},{.72f,.009f,.051f}};
            for(int i=0;i<petals;++i){
                int ring=i/12;
                float a=tau*(float(i%12)+.5f*ring)/12.f;
                float size=ring?.845f:1.194f, r=ring?.222f:.415f;
                V p{1.04f+.023f*i,1.51f+r*std::cos(a),r*std::sin(a)};
                draw(leaf,pose(p,{1,size,size},a),colors[3*ring+i%3],i);
            }
        }else{
            const V colors[]={{.85f,.12f,.03f},{1.f,.47f,.025f},{.93f,.25f,.062f},{.49f,.096f,.22f},
                              {.49f,.075f,.18f},{.304f,.033f,.26f},{.067f,.058f,.242f},{.012f,.23f,.32f},
                              {.016f,.168f,.196f},{.003f,.191f,.17f},{.008f,.054f,.119f},{.003f,.016f,.043f}};
            for(int i=0;i<sheets;++i){
                draw(ridges[i],pose({1.f+.057f*i,.84f,0},{1.f,1.f,1.f}),colors[i],i);
            }
        }
    }
};
}
