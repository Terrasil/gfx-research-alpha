#!/usr/bin/env python3
"""Headless OpenGL shader/link and resolve checks (Linux EGL, NumPy). No hardware timings."""
import ctypes as C
import os
from pathlib import Path
import numpy as np

os.environ.setdefault('EGL_PLATFORM','surfaceless')
os.environ.setdefault('MESA_GL_VERSION_OVERRIDE','4.6')
os.environ.setdefault('MESA_GLSL_VERSION_OVERRIDE','460')
E=C.CDLL('libEGL.so.1')
P=C.c_void_p; I=C.c_int; U=C.c_uint; F=C.c_float; S=C.c_char_p

def egl(name,restype,*types):
    f=getattr(E,name); f.restype=restype; f.argtypes=types; return f
getdisplay=egl('eglGetDisplay',P,P)
init=egl('eglInitialize',U,P,C.POINTER(I),C.POINTER(I))
bind=egl('eglBindAPI',U,U)
choose=egl('eglChooseConfig',U,P,C.POINTER(I),C.POINTER(P),I,C.POINTER(I))
create=egl('eglCreateContext',P,P,P,P,C.POINTER(I))
make=egl('eglMakeCurrent',U,P,P,P,P)
proc=egl('eglGetProcAddress',P,S)
display=getdisplay(None)
major=I(); minor=I(); assert init(display,C.byref(major),C.byref(minor)), 'EGL initialization failed'
assert bind(0x30A2)
attrs=(I*5)(0x3033,1,0x3040,8,0x3038)
config=P(); count=I(); assert choose(display,attrs,C.byref(config),1,C.byref(count)) and count.value
context=create(display,config,None,(I*7)(0x3098,4,0x30FB,6,0x30FD,1,0x3038))
assert context and make(display,None,None,context),'OpenGL context failed'

def gl(name,ret,*args):
    a=proc(name.encode()); assert a,name
    return C.CFUNCTYPE(ret,*args)(a)
getstr=gl('glGetString',S,U); print('Renderer:',getstr(0x1F01).decode()); print('OpenGL:',getstr(0x1F02).decode())
createShader=gl('glCreateShader',U,U); source=gl('glShaderSource',None,U,I,C.POINTER(S),C.POINTER(I)); compileShader=gl('glCompileShader',None,U)
getShader=gl('glGetShaderiv',None,U,U,C.POINTER(I)); shaderLog=gl('glGetShaderInfoLog',None,U,I,C.POINTER(I),P)
createProgram=gl('glCreateProgram',U); attach=gl('glAttachShader',None,U,U); link=gl('glLinkProgram',None,U); getProgram=gl('glGetProgramiv',None,U,U,C.POINTER(I)); programLog=gl('glGetProgramInfoLog',None,U,I,C.POINTER(I),P)
use=gl('glUseProgram',None,U); location=gl('glGetUniformLocation',I,U,S); uniform=gl('glUniform1i',None,I,I)
createTex=gl('glCreateTextures',None,U,I,C.POINTER(U)); storage2=gl('glTextureStorage2D',None,U,I,U,I,I); storage3=gl('glTextureStorage3D',None,U,I,U,I,I,I)
param=gl('glTextureParameteri',None,U,U,I); sub2=gl('glTextureSubImage2D',None,U,I,I,I,I,I,U,U,P); sub3=gl('glTextureSubImage3D',None,U,I,I,I,I,I,I,I,U,U,P)
bindTex=gl('glBindTextureUnit',None,U,U); bindImage=gl('glBindImageTexture',None,U,U,I,U,I,U,U); dispatch=gl('glDispatchCompute',None,U,U,U); barrier=gl('glMemoryBarrier',None,U)
getImage=gl('glGetTextureImage',None,U,I,U,U,I,P); deleteTex=gl('glDeleteTextures',None,I,C.POINTER(U)); error=gl('glGetError',U)
root=Path(__file__).resolve().parents[1]/'shaders'
stages={'.vert':0x8B31,'.frag':0x8B30,'.geom':0x8DD9,'.comp':0x91B9}
def program(*files):
    p=createProgram()
    for file in files:
        path=root/file; shader=createShader(stages[path.suffix]); code=S(path.read_bytes()); source(shader,1,C.byref(code),None); compileShader(shader)
        ok=I(); getShader(shader,0x8B81,C.byref(ok))
        if not ok.value:
            log=C.create_string_buffer(16384); shaderLog(shader,len(log),None,log); raise RuntimeError(f'{file}: {log.value.decode()}')
        attach(p,shader)
    link(p); ok=I(); getProgram(p,0x8B82,C.byref(ok))
    if not ok.value:
        log=C.create_string_buffer(16384); programLog(p,len(log),None,log); raise RuntimeError(f'{files}: {log.value.decode()}')
    print('PASS link:',', '.join(files)); return p

for file in ['pattern_opaque.frag','legacy_pattern_capture.frag','legacy_pattern_coverage.frag','opaque_gbuffer.frag','raw_dither.frag','layered_wboit_support.frag','forward_reference.frag','depth_peel.frag','transparent_wboit.frag','global_reveal.frag']:
    program('scene.vert',file)
for file in ['depth_peel_accumulate.frag','depth_peel_resolve.frag','wboit_resolve.frag','layered_wboit_resolve.frag','display.frag']:
    program('fullscreen.vert',file)
program('scene.vert','layered_wboit.geom','transparent_layered_wboit.frag')
program('deferred_lighting_full.comp')
p=program('legacy_pattern_resolve.comp')

def texture(w,h,fmt,target=0x0DE1,words=1):
    t=U(); createTex(target,1,C.byref(t))
    if target==0x0DE1: storage2(t,1,fmt,w,h)
    else: storage3(t,1,fmt,w,h,words)
    param(t,0x2801,0x2600); param(t,0x2800,0x2600)
    return t

def run(n,mode,lit,depth,mask):
    h,w,_=lit.shape; words=1 if n<=5 else 2
    a=texture(w,h,0x881A); b=texture(w,h,0x822E); c=texture(w,h,0x8236,0x8C1A,words); d=texture(w,h,0x881A); e=texture(w,h,0x881A)
    sub2(a,0,0,0,w,h,0x1908,0x1406,lit.ctypes.data); sub2(b,0,0,0,w,h,0x1903,0x1406,depth.ctypes.data)
    sub3(c,0,0,0,0,w,h,words,0x8D94,0x1405,mask.ctypes.data)
    use(p); bindTex(0,a);bindTex(1,b);bindTex(2,c)
    bindImage(0,d,0,0,0,0x88B9,0x881A);bindImage(1,e,0,0,0,0x88B9,0x881A)
    uniform(location(p,b'uKernel'),n);uniform(location(p,b'uMode'),mode)
    tiles=((w+n-1)//n)*((h+n-1)//n); pg=64//(n*n);groups=(tiles+pg-1)//pg
    dispatch(groups,1,1);barrier(0xffffffff)
    out=np.empty((h,w,4),np.float32);meta=np.empty_like(out)
    getImage(d,0,0x1908,0x1406,out.nbytes,out.ctypes.data);getImage(e,0,0x1908,0x1406,meta.nbytes,meta.ctypes.data)
    assert error()==0,'GL error'
    for t in (a,b,c,d,e):deleteTex(1,C.byref(t))
    return out,meta

def expected(n,mode,lit,depth,mask):
    h,w,_=lit.shape; out=np.empty_like(lit); meta=np.empty((h,w),np.float32)
    # Texture is RGBA16F; use the actual stored values for the oracle.
    lit=lit.astype(np.float16).astype(np.float32)
    for y in range(h):
        for x in range(w):
            ox=x//n*n;oy=y//n*n; bg=lit[y,x,:3] if lit[y,x,3]==0 else lit[oy,ox,:3]
            layers=[]
            for i in range(1,n*n):
                sx=ox+i%n;sy=oy+i//n
                if sx>=w or sy>=h:continue
                if mode&1 and not (int(mask[i//32,y,x])&(1<<(i%32))):continue
                c=lit[sy,sx];
                if c[3]>0: layers.append((depth[sy,sx],c))
            if mode&2:layers.sort(key=lambda t:t[0])
            trans=1.;sumc=np.zeros(3);weight=0.
            for z,c in layers:
                a=float(c[3]);sumc+=c[:3]*a*(trans if mode&2 else 1);weight+=a;trans*=1-a
            if not mode&2 and weight:sumc*= (1-trans)/weight
            out[y,x]=[* (sumc+bg*trans),1];meta[y,x]=1-trans
    return out,meta
rng=np.random.default_rng(42)
for n in range(1,9):
    w=2*n+1;h=2*n+3;lit=rng.uniform(0,1,(h,w,4)).astype(np.float32);depth=rng.uniform(0,1,(h,w)).astype(np.float32)
    lit[:,:,3][rng.random((h,w))<.4]=0;lit[::n,::n,3]=0
    mask=rng.integers(0,2**32-1,(1 if n<=5 else 2,h,w),dtype=np.uint32)
    for mode in range(4):
        out,meta=run(n,mode,lit,depth,mask);ref,alpha=expected(n,mode,lit,depth,mask)
        assert np.max(np.abs(out-ref))<0.002,(n,mode,np.max(np.abs(out-ref)))
        assert np.max(np.abs(meta[:,:,0]-alpha))<0.001,(n,mode)
    print(f'PASS resolve: {n}x{n}, all 4 modes, partial border tiles, random coverage/depth')
print('All shader and resolve checks passed.')

# Full-screen analytic scene: 3 different layers, silhouettes, varying opacity,
# checkerboard background. Reference is exact per-pixel sorted compositing.
# Only input samples are synthetic; the resolve itself runs the actual shader.
import csv
h,w=95,127
y,x=np.mgrid[0:h,0:w]; X=x/(w-1);Y=y/(h-1)
bg=np.stack([.12+.35*((x//7+y//7)%2),.2+.35*X,.15+.3*Y],axis=-1).astype(np.float32)
shapes=[((X-.42)**2/(.31**2)+(Y-.48)**2/(.38**2)<1),((X>.22)&(X<.9)&(Y>.24)&(Y<.73)),((np.abs(Y-.25-.55*X)<.055)&(X>.08)&(X<.94))]
colors=[np.broadcast_to([.95,.15,.1],bg.shape),np.broadcast_to([.1,.8,.2],bg.shape),np.broadcast_to([.2,.25,.95],bg.shape)]
alpha=[(.35+.4*X)*shapes[0],(.55-.25*Y)*shapes[1],.75*shapes[2]]
ref=bg.astype(np.float64).copy();trans=np.ones((h,w))
for i in reversed(range(3)):ref=colors[i]*alpha[i][...,None]+ref*(1-alpha[i][...,None])
for a in alpha:trans*=1-a
refalpha=1-trans
outdir=Path(__file__).resolve().parents[1]/'results'/'verification';outdir.mkdir(parents=True,exist_ok=True)
with (outdir/'legacy_synthetic_scene.csv').open('w',newline='') as stream:
    writer=csv.writer(stream);writer.writerow(['kernel','mode','rgb_rmse','alpha_mae','false_positive_fraction','false_negative_fraction'])
    for n in (2,3,4,5,8):
        phase=x%n+(y%n)*n;lit=np.zeros((h,w,4),np.float32);lit[:,:,:3]=bg;depth=np.ones((h,w),np.float32);mask=np.zeros((1 if n<=5 else 2,h,w),np.uint32)
        for i in range(3):
            selected=(phase==i+1)&shapes[i];lit[selected,:3]=colors[i][selected];lit[selected,3]=alpha[i][selected];depth[selected]=.2+.2*i
            mask[0]|=shapes[i].astype(np.uint32)<<(i+1)
        for mode in range(4):
            out,meta=run(n,mode,lit,depth,mask);a=meta[:,:,0]
            vals=[float(np.sqrt(np.mean((out[:,:,:3]-ref)**2))),float(np.mean(np.abs(a-refalpha))),float(np.mean((a>.001)&(refalpha<=.001))),float(np.mean((a<=.001)&(refalpha>.001)))]
            writer.writerow([n,['weighted','weighted-edge','ordered','ordered-edge'][mode],*vals])
print('PASS synthetic scene: actual shader output quality metrics written to results/verification/legacy_synthetic_scene.csv.')
