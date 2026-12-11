#!/usr/bin/env python3
"""Independent EGL checks for new v7 shaders. Uses existing v6 raster harness (no GUI/base)."""
from pathlib import Path
# Load only shared setup and helper functions, not the old timing suite or file writes.
code=Path(__file__).with_name('gl_compute_test.py').read_text()
exec(compile(code[:code.index('\nrows=[]')],str(Path(__file__).with_name('gl_compute_test.py')), 'exec'))
for f in ['stochastic_single.frag','hybrid_tail.frag','deferred_dither.frag']:
    program('scene.vert',f)
hybrid=program('fullscreen.vert','hybrid_resolve.frag')
abl=program('pattern_resolve_ablation.comp')
fil=program('deferred_dither_filter.comp')
# Main shader must match ablation shader mode zero exactly. Test all ablations finite.
original=p_ordered
for count in [4,24]:
    objs=scene(count)
    p_ordered=original
    ref,rm,*_=run_actual(3,objs,mode=2)
    p_ordered=abl
    for mode in range(6):
        use(abl);seti(abl,'uAblation',mode)
        im,md,*_=run_actual(3,objs,mode=2)
        assert np.isfinite(im).all() and np.array_equal(md[:,:,0],rm[:,:,0]),(count,mode)
        if mode==0:assert np.array_equal(im,ref),(count,np.max(np.abs(im-ref)))
    print('PASS ablation mode 0 equals original, modes 1-5 finite, alpha preserved:',count)
p_ordered=original
# Hybrid final composition: premultiplied two-front accumulator, weighted tail,
# revealage and opaque background. Half precision storage tolerance.
w2,h2=4,4
vals=[[.2,.4,.6,1],[.6,.2,.4,2],[.4,0,0,0],[.15,.1,.05,.5]]
tex=[texture(w2,h2,0x881A) for _ in vals];outs=[texture(w2,h2,0x881A) for _ in range(2)]
for t,v in zip(tex,vals):
    data=np.tile(np.array(v,np.float32),(h2,w2,1));sub2(t,0,0,0,w2,h2,0x1908,0x1406,data.ctypes.data)
fbo=U();fboCreate(1,C.byref(fbo))
for i,t in enumerate(outs):fboTex(fbo,0x8CE0+i,t,0)
fboDraw(fbo,2,(U*2)(0x8CE0,0x8CE1));assert fboCheck(fbo,0x8D40)==0x8CD5
bindFbo(0x8D40,fbo);viewport(0,0,w2,h2);disable(0x0B71);disable(0x0BE2);use(hybrid)
for i,t in enumerate(tex):bindTex(i,t)
draw(4,0,3);barrier(0xffffffff)
expected=np.array(vals[3][:3])+(1-vals[3][3])*(np.array(vals[1][:3])/vals[1][3]*(1-vals[2][0])+np.array(vals[0][:3])*vals[2][0])
assert np.max(np.abs(read(outs[0],w2,h2)[:,:,:3]-expected))<.002
assert np.max(np.abs(read(outs[1],w2,h2)[:,:,0]-.8))<.002
print('PASS hybrid resolve RGB and aggregate opacity')
bindFbo(0x8D40,0)
# Filter: one transparent sample in a flat 3x3 neighbourhood. Exact box average.
image=np.zeros((h2,w2,4),np.float32);image[:,:,:3]=.25;image[1,1]=[1,0,0,1]
sub2(tex[0],0,0,0,w2,h2,0x1908,0x1406,image.ctypes.data);use(fil);bindTex(0,tex[0]);bindImage(0,outs[0],0,0,0,0x88B9,0x881A);bindImage(1,outs[1],0,0,0,0x88B9,0x881A);dispatch(1,1,1);barrier(0xffffffff)
assert np.max(np.abs(read(outs[0],w2,h2)[1,1,:3]-image[:3,:3,:3].mean((0,1))))<.001
assert abs(read(outs[1],w2,h2)[1,1,0]-1/9)<.001
assert error()==0
print('PASS filtered dither reconstruction')
