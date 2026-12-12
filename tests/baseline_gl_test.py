#!/usr/bin/env python3
"""Independent GL raster/compositing regression for the comparison baselines."""
from pathlib import Path
code=Path(__file__).with_name('gl_compute_test.py').read_text()
exec(compile(code[:code.index('\nrows=[]')],str(Path(__file__).with_name('gl_compute_test.py')),'exec'))
blend=gl('glBlendFuncSeparatei',None,U,U,U,U,U);equation=gl('glBlendEquationi',None,U,U)
width,height=16,16
COLOR=0x8CE0;DEPTH=0x8D00;FBO=0x8D40;DTEST=0x0B71;BLEND=0x0BE2
zero=(F*4)(0,0,0,0);one=(F*4)(1,1,1,1)
def target(formats,depth=False):
    f=U();fboCreate(1,C.byref(f));ts=[texture(width,height,x) for x in formats]
    for i,t in enumerate(ts):fboTex(f,COLOR+i,t,0)
    fboDraw(f,len(ts),(U*len(ts))(*[COLOR+i for i in range(len(ts))]))
    d=texture(width,height,0x8CAC) if depth else None
    if d:fboTex(f,DEPTH,d,0)
    assert fboCheck(f,FBO)==0x8CD5
    return f,ts,d
def bind_target(t):bindFbo(FBO,t[0]);viewport(0,0,width,height)
def data(t,v,channels=4):
    a=np.tile(np.array(v,np.float32),(height,width,1));sub2(t,0,0,0,width,height,0x1908 if channels==4 else 0x1903,0x1406,a.ctypes.data)
def draw_layer(p,z,c,a):
    use(p);seti(p,'uLightCount',0);uniform3(location(p,b'uEye'),0,0,10);rectangle(p,(-1,-1,1,1),z,c,a,1,3,0)
def pixel(t):return read(t,width,height)[height//2,width//2]
# Three distinct depths and a fourth hidden behind the opaque geometry.
layers=[(-.65,[1,0,0],.5),(-.25,[0,1,0],.35),(.25,[0,0,1],.6),(.9,[1,1,1],.9)]
bg=np.array([.02,.04,.06],np.float32);opacity=1.;premul=np.zeros(3)
for z,c,a in layers[:3]:premul+=opacity*a*np.array(c)*.028;opacity*=1-a
expected=premul+opacity*bg
opaque=texture(width,height,0x8CAC);d=np.full((height,width),.8,np.float32);sub2(opaque,0,0,0,width,height,0x1902,0x1406,d.ctypes.data)
bgt=texture(width,height,0x881A);data(bgt,[*bg,1]);
forward=program('scene.vert','forward_reference.frag');peel=program('scene.vert','depth_peel.frag');acc=program('fullscreen.vert','depth_peel_accumulate.frag');resolve=program('fullscreen.vert','depth_peel_resolve.frag')
ft=target([0x881A],True);bind_target(ft);clearBuffer(0x1800,0,(F*4)(*bg,1));clearBuffer(0x1801,0,(F*1)(.8));enable(DTEST);depthFunc(0x0201);depthMask(0);enable(BLEND);equation(0,0x8006);blend(0,0x0302,0x0303,0x0302,0x0303);bindTex(1,opaque)
use(forward);seti(forward,'uNearestOnly',0)
for z,c,a in reversed(layers):draw_layer(forward,z,c,a)
barrier(0xffffffff);assert np.max(np.abs(pixel(ft[1][0])[:3]-expected))<.0002,(pixel(ft[1][0]),expected)
print('PASS sorted forward: back-to-front RGB and opaque depth rejection')
disable(BLEND);depthMask(1)
pa,pb=target([0x881A],True),target([0x881A],True);at=target([0x881A,0x822E]);bind_target(at);clearBuffer(0x1800,0,zero);clearBuffer(0x1800,1,zero)
for i in range(4):
    cur,prev=(pa,pb) if i%2==0 else (pb,pa)
    bind_target(cur);enable(DTEST);depthMask(1);disable(BLEND);clearBuffer(0x1800,0,zero);clearBuffer(0x1801,0,(F*1)(1));bindTex(1,opaque);bindTex(2,opaque if i==0 else prev[2]);use(peel);seti(peel,'uFirstLayer',int(i==0));seti(peel,'uStrictDepth',1)
    for z,c,a in [layers[j] for j in [2,0,3,1]]:draw_layer(peel,z,c,a)
    bind_target(at);disable(DTEST);depthMask(0);enable(BLEND);equation(0,0x8006);equation(1,0x8006);blend(0,0x0305,1,0x0305,1);blend(1,1,1,1,1);use(acc);bindTex(0,cur[1][0]);draw(4,0,3);disable(BLEND);depthMask(1)
barrier(0xffffffff);assert np.all(read(at[1][1],width,height,1)==3)
assert np.max(np.abs(pixel(at[1][0])-np.array([*premul,1-opacity])))<.0006
rt=target([0x881A]);bind_target(rt);use(resolve);bindTex(0,at[1][0]);bindTex(1,bgt);draw(4,0,3);barrier(0xffffffff);assert np.max(np.abs(pixel(rt[1][0])[:3]-expected))<.0006
print('PASS depth peeling: arbitrary draw order, exact count=3, aggregate alpha and RGB')
# Standard accumulation/reveal blending and final WBOIT resolve.
wp=program('scene.vert','transparent_wboit.frag');wr=program('fullscreen.vert','wboit_resolve.frag');wt=target([0x881A,0x822D]);wo=target([0x881A,0x881A]);bind_target(wt);clearBuffer(0x1800,0,zero);clearBuffer(0x1800,1,one);disable(DTEST);enable(BLEND);equation(0,0x8006);equation(1,0x8006);blend(0,1,1,1,1);blend(1,0,0x0301,0,0x0301);bindTex(0,opaque);use(wp);setf(wp,'uDepthExponent',2)
for z,c,a in layers:draw_layer(wp,z,c,a)
disable(BLEND);bind_target(wo);use(wr);bindTex(0,bgt);bindTex(1,wt[1][0]);bindTex(2,wt[1][1]);draw(4,0,3);barrier(0xffffffff)
assert abs(pixel(wo[1][1])[0]-(1-opacity))<.002
weights=np.array([a*np.clip(np.clip(a*8+.01,.01,8)*(.35+.65*np.clip(1-(z*.5+.5),.02,1)**2),.01,8) for z,c,a in layers[:3]])
expected_w=(1-opacity)*(weights@np.array([c for z,c,a in layers[:3]])/weights.sum()*.028)+opacity*bg
assert np.max(np.abs(pixel(wo[1][0])[:3]-expected_w))<.0003
print('PASS WBOIT: weighted RGB, multiplicative revealage, opaque occlusion')
# Layered WBOIT far tail must still contribute to at least one layer.
lp=program('scene.vert','layered_wboit.geom','transparent_layered_wboit.frag');lf=U();fboCreate(1,C.byref(lf));la=texture(width,height,0x881A,0x8C1A,8);lr=texture(width,height,0x822D,0x8C1A,8);fboTex(lf,COLOR,la,0);fboTex(lf,COLOR+1,lr,0);fboDraw(lf,2,(U*2)(COLOR,COLOR+1));assert fboCheck(lf,FBO)==0x8CD5
front=texture(width,height,0x822E);data(front,[.1],1);bindFbo(FBO,lf);clearBuffer(0x1800,0,zero);clearBuffer(0x1800,1,one);enable(BLEND);bindTex(0,opaque);bindTex(1,front);use(lp);seti(lp,'uBinCount',8);setf(lp,'uDepthExponent',2);setf(lp,'uNearPlane',.03);setf(lp,'uFarPlane',250);setf(lp,'uLayerDepthSpan',1);draw_layer(lp,0,[1,0,0],.5);disable(BLEND);barrier(0xffffffff)
all_la=np.empty((8,height,width,4),np.float32);getImage(la,0,0x1908,0x1406,all_la.nbytes,all_la.ctypes.data);assert all_la[-1,height//2,width//2,3]>0
print('PASS Layered WBOIT: far-tail color retained in last bin')
assert error()==0
# Verify raw and deferred dither share a deterministic sample selection and respect opaque depth.
setu=gl('glUniform1ui',None,I,U)
for stochastic in [False,True]:
    fp=program('scene.vert','stochastic_single.frag' if stochastic else 'raw_dither.frag');dp=program('scene.vert','deferred_dither.frag')
    masks=[]
    for prog,isdeferred in [(fp,False),(dp,True)]:
        tt=target([0x881A]*(3 if isdeferred else 2),True);bind_target(tt);depthMask(1);enable(DTEST);depthFunc(0x0201);disable(BLEND)
        for i in range(len(tt[1])):clearBuffer(0x1800,i,zero)
        clearBuffer(0x1801,0,(F*1)(.8));bindTex(0,opaque);use(prog);seti(prog,'uStochastic',int(stochastic));setu(location(prog,b'uSurfaceId'),17);draw_layer(prog,0,[1,0,0],.5)
        barrier(0xffffffff);mask=read(tt[1][1],width,height)[:,:,3]>.5 if isdeferred else read(tt[1][1],width,height)[:,:,0]>.5
        assert 0<mask.sum()<width*height
        draw_layer(prog,.9,[0,1,0],1.);barrier(0xffffffff)
        after=read(tt[1][1],width,height)[:,:,3]>.5 if isdeferred else read(tt[1][1],width,height)[:,:,0]>.5
        assert np.array_equal(mask,after);masks.append(mask)
    assert np.array_equal(*masks)
    print('PASS matched forward/deferred '+('stochastic' if stochastic else 'Bayer screen-door')+' sample selection and opaque occlusion')
assert error()==0
