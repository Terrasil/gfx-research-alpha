#!/usr/bin/env python3
"""Independent Mesa/EGL regression checks for new scene material, overdraw and SSAO."""
from pathlib import Path
code=Path(__file__).with_name('gl_compute_test.py').read_text()
exec(compile(code[:code.index('\nrows=[]')],str(Path(__file__).with_name('gl_compute_test.py')),'exec'))
for f in ['stochastic_single.frag','hybrid_tail.frag','deferred_dither.frag']:
    program('scene.vert',f)
program('scene.vert','layered_wboit.geom','transparent_layered_wboit.frag')
over=program('scene.vert','overdraw.frag'); ao=program('deferred_lighting_ssao.comp')
# Count two overlapping constant-alpha quads, one of which reuses a surface slot.
ww,hh=32,24
fbo=U();fboCreate(1,C.byref(fbo));target=texture(ww,hh,0x881A);depth=texture(ww,hh,0x8CAC);counts=texture(ww,hh,0x8236,0x8C1A,3)
fboTex(fbo,0x8CE0,target,0);fboDraw(fbo,1,(U*1)(0x8CE0));assert fboCheck(fbo,0x8D40)==0x8CD5
D=np.ones((hh,ww),np.float32);sub2(depth,0,0,0,ww,hh,0x1902,0x1406,D.ctypes.data)
clearTex(counts,0,0x8D94,0x1405,C.byref(U(0)));barrier(0xffffffff)
bindFbo(0x8D40,fbo);viewport(0,0,ww,hh);disable(0x0B71);disable(0x0BE2);disable(0x0B44);colorMask(0,0,0,0);depthMask(0)
bindTex(1,depth);bindImage(0,counts,0,1,0,0x88BA,0x8236)
for z,slot in [(-.6,1),(-.3,1),(.1,2)]:rectangle(over,(-1,-1,1,1),z,[1,1,1],.5,slot,3,0)
barrier(0xffffffff);ct=read(counts,ww,hh,1,np.uint32,3);assert np.all(ct[0]==3) and np.all(ct[1]==6) and np.all(ct[2]==0)
print('PASS overdraw: 3 fragments, 2 unique surface slots at every pixel')
clearTex(counts,0,0x8D94,0x1405,C.byref(U(0)));barrier(0xffffffff)
rectangle(over,(-1,-1,1,1),-.5,[1,1,1],.5,1,3,0,am=4);barrier(0xffffffff);ct=read(counts,ww,hh,1,np.uint32,3)
assert ct[0,hh//2,ww//2]==1 and ct[0,0,0]==0
print('PASS procedural smoke: center covered, transparent corner rejected')
colorMask(1,1,1,1);depthMask(1);bindFbo(0x8D40,0)
# AO: a point at the origin with normal +Z; samples .3 units above it.
# Identical positions, only material opacity changes. AO must monotonically
# increase when transparent occluders become less opaque; planar case AO=1.
w2=h2=24; ts=[texture(w2,h2,0x881A) for _ in range(3)];out=texture(w2,h2,0x881A);amap=texture(w2,h2,0x822D)
center=(12,12);X2,Y2=np.meshgrid(np.arange(w2),np.arange(h2));pos=np.zeros((h2,w2,4),np.float32);pos[:,:,0]=(X2-12)*.01;pos[:,:,1]=(Y2-12)*.01;pos[:,:,2]=.3;pos[:,:,3]=2;pos[12,12]=[0,0,0,1]
normal=np.empty_like(pos);normal[:]=[.5,.5,1,.2];albedo=np.empty_like(pos);albedo[:]=[.5,.5,.5,.5]
for t,a in zip(ts,[albedo,normal,pos]):sub2(t,0,0,0,w2,h2,0x1908,0x1406,a.ctypes.data)
def run(mode,strength=0.75):
    use(ao);seti(ao,'uAoMode',mode);setf(ao,'uAoStrength',strength);seti(ao,'uLightCount',0)
    uniform3(location(ao,b'uEye'),0,0,3)
    for i,t in enumerate(ts):bindTex(i,t)
    bindImage(0,out,0,0,0,0x88B9,0x881A);bindImage(1,amap,0,0,0,0x88B9,0x822D);dispatch(3,1,1);barrier(0xffffffff)
    return read(amap,w2,h2,1)[12,12,0]
naive=run(1);weighted=run(2);assert naive<weighted<1,(naive,weighted)
shaded=read(out,w2,h2)[12,12,:3].copy();run(2,0.0);unshaded=read(out,w2,h2)[12,12,:3]
assert np.max(np.abs(shaded-unshaded*(.25+.75*weighted)))<.0001 and np.all(shaded<unshaded)
print('PASS SSAO strength changes lit RGB, not just mask')
normal[:,:,3]=1;sub2(ts[1],0,0,0,w2,h2,0x1908,0x1406,normal.ctypes.data);assert abs(run(2)-naive)<.001
pos[:,:,2]=0;sub2(ts[2],0,0,0,w2,h2,0x1908,0x1406,pos.ctypes.data);assert abs(run(2)-1)<.001
assert error()==0
print(f'PASS SSAO: naive={naive:.5f}, alpha-weighted={weighted:.5f}, flat plane=1')
