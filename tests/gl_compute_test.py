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

for file in ['pattern_opaque.frag','pattern_capture.frag','pattern_coverage.frag','opaque_gbuffer.frag','raw_dither.frag','layered_wboit_support.frag','forward_reference.frag','depth_peel.frag','transparent_wboit.frag','global_reveal.frag']:
    program('scene.vert',file)
for file in ['depth_peel_accumulate.frag','depth_peel_resolve.frag','wboit_resolve.frag','layered_wboit_resolve.frag','display.frag']:
    program('fullscreen.vert',file)
program('scene.vert','layered_wboit.geom','transparent_layered_wboit.frag')
lighting=program('deferred_lighting_full.comp')
p=program('pattern_resolve.comp')
p_ordered=program('pattern_resolve_ordered.comp')
p_binned=program('pattern_resolve_binned.comp')

def texture(w,h,fmt,target=0x0DE1,words=1):
    t=U(); createTex(target,1,C.byref(t))
    if target==0x0DE1: storage2(t,1,fmt,w,h)
    else: storage3(t,1,fmt,w,h,words)
    param(t,0x2801,0x2600); param(t,0x2800,0x2600)
    return t


# Actual raster coverage/capture and actual compute resolve. For these numeric
# image comparisons, identity lighting (albedo RGB) isolates reconstruction.
# Full deferred lighting is compiled above; application GPU timings are separate.
import csv
import time
import statistics
fboCreate=gl('glCreateFramebuffers',None,I,C.POINTER(U)); fboTex=gl('glNamedFramebufferTexture',None,U,U,U,I); fboDraw=gl('glNamedFramebufferDrawBuffers',None,U,I,C.POINTER(U)); fboCheck=gl('glCheckNamedFramebufferStatus',U,U,U); bindFbo=gl('glBindFramebuffer',None,U,U)
vaoCreate=gl('glCreateVertexArrays',None,I,C.POINTER(U)); bufCreate=gl('glCreateBuffers',None,I,C.POINTER(U)); bufData=gl('glNamedBufferData',None,U,C.c_ssize_t,P,U); vaoBuf=gl('glVertexArrayVertexBuffer',None,U,U,U,C.c_ssize_t,I); vaoEnable=gl('glEnableVertexArrayAttrib',None,U,U); vaoFormat=gl('glVertexArrayAttribFormat',None,U,U,I,U,U,U); vaoBinding=gl('glVertexArrayAttribBinding',None,U,U,U); bindVao=gl('glBindVertexArray',None,U); draw=gl('glDrawArrays',None,U,I,I)
viewport=gl('glViewport',None,I,I,I,I); enable=gl('glEnable',None,U); disable=gl('glDisable',None,U); depthMask=gl('glDepthMask',None,U); depthFunc=gl('glDepthFunc',None,U); colorMask=gl('glColorMask',None,U,U,U,U); clearBuffer=gl('glClearBufferfv',None,U,I,C.POINTER(F)); clearTex=gl('glClearTexImage',None,U,I,U,U,P)
uniformf=gl('glUniform1f',None,I,F); uniform3=gl('glUniform3f',None,I,F,F,F); uniformMat=gl('glUniformMatrix4fv',None,I,I,U,P); copy=gl('glCopyImageSubData',None,U,U,I,I,I,I,U,U,I,I,I,I,I,I,I)
v5cap=program('scene.vert','v5_pattern_capture.frag');v5cov=program('scene.vert','v5_pattern_coverage.frag');v5weighted=program('v5_pattern_resolve.comp');v5ordered=program('v5_pattern_resolve_ordered.comp')
finish=gl('glFinish',None)
cap=program('scene.vert','pattern_capture.frag'); cov=program('scene.vert','pattern_coverage.frag'); cap_depth=program('scene.vert','pattern_capture_depth.frag'); cov_depth=program('scene.vert','pattern_coverage_depth.frag'); op=program('scene.vert','pattern_opaque.frag'); legacy=program('legacy_pattern_resolve.comp')
vao=U();vbo=U();vaoCreate(1,C.byref(vao));bufCreate(1,C.byref(vbo));vaoBuf(vao,0,vbo,0,32)
for i,(count,offset) in enumerate([(3,0),(3,12),(2,24)]):
    vaoEnable(vao,i);vaoFormat(vao,i,count,0x1406,0,offset);vaoBinding(vao,i,0)
bindVao(vao)
identity=np.eye(4,dtype=np.float32)
def seti(prog,name,val):uniform(location(prog,name.encode()),val)
def setf(prog,name,val):uniformf(location(prog,name.encode()),val)
def rectangle(prog,rect,z,rgb,a,slot,n,phase,am=0,visibility=0):
    use(prog); uniformMat(location(prog,b'uModel'),1,0,identity.ctypes.data);uniformMat(location(prog,b'uMvp'),1,0,identity.ctypes.data)
    uniform3(location(prog,b'uBaseColor'),*rgb);setf(prog,'uAlpha',a);setf(prog,'uRoughness',.5)
    for key,val in [('uUseBaseTexture',0),('uKernel',n),('uSlotBase',slot),('uTwoSidedLayer',0),('uPhase',phase),('uAlphaMode',am),('uPattern',0),('uVisibility',visibility)]:seti(prog,key,val)
    x0,y0,x1,y1=rect
    def zz(x,y):return z if np.isscalar(z) else z[0]+z[1]*x+z[2]*y
    arr=np.array([[x,y,zz(x,y),0,0,1,u,v] for x,y,u,v in [(x0,y0,0,0),(x1,y0,1,0),(x1,y1,1,1),(x0,y0,0,0),(x1,y1,1,1),(x0,y1,0,1)]],np.float32)
    bufData(vbo,arr.nbytes,arr.ctypes.data,0x88E8);draw(4,0,6)
def read(t,w,h,channels=4,typ=np.float32,words=0):
    arr=np.empty((words,h,w) if words else (h,w,channels),typ)
    fmt=0x8D94 if typ==np.uint32 else 0x1908 if channels==4 else 0x1903
    getImage(t,0,fmt,0x1405 if typ==np.uint32 else 0x1406,arr.nbytes,arr.ctypes.data);return arr
w,h=80,64
# Pixel aligned quads, distinct material colors and depths; use a structured
# background with a sharp opaque depth discontinuity outside glass.
y,x=np.mgrid[0:h,0:w]; X=2*(x+.5)/w-1;Y=2*(y+.5)/h-1
bg=np.zeros((h,w,3),np.float32);bg[:]=[.18,.24,.31];bg[:,w//2:]=[.54,.48,.21]
bgdepth=np.full((h,w,1),.95,np.float32);bgdepth[:,w//2:]=.875
rng=np.random.default_rng(128)
def scene(count):
    objs=[]
    for j in range(count):
        rect=(-.83+.10*(j%4),-.79+.09*(j%5),.78-.07*(j%3),.79-.09*(j%4))
        if count==1: rect=(-.025,-.9,0.0,.9) # exactly one pixel wide, pattern rescue
        rgb=rng.uniform(.12,.95,3);a=.18+.54*((j*7)%11)/10
        z=-.75+1.35*j/max(count,1)
        objs.append((rect,z,rgb,a,j+1))
    return objs

def expected_scene(objs):
    mask=np.zeros((h,w),np.uint64);trans=np.ones((h,w));ref=bg.astype(np.float64).copy();alpha_sum=np.zeros((h,w));weighted=np.zeros_like(ref)
    for rect,z,c,a,slot in reversed(objs):
        xx,yy,xx1,yy1=rect;m=(X>=xx)&(X<xx1)&(Y>=yy)&(Y<yy1)
        mask[m]|=np.uint64(1)<<np.uint64(slot);trans[m]*=1-a;ref[m]=a*c+(1-a)*ref[m];alpha_sum[m]+=a;weighted[m]+=a*c
    weighted=np.divide(weighted,alpha_sum[...,None],out=np.zeros_like(weighted),where=alpha_sum[...,None]>0)*(1-trans[...,None])+bg*trans[...,None]
    return mask,trans,ref,weighted

def run_actual(n,objs,phase=0,mode=0,history=None,frames=0,real_lighting=False,version=6,measure=None):
    anchored=bool(mode&2) and version==6
    words=5 if anchored else 3
    fbo=U();fboCreate(1,C.byref(fbo));at=[texture(w,h,0x881A) for _ in range(3)];d=texture(w,h,0x8CAC);od=texture(w,h,0x8CAC);m=texture(w,h,0x8236,0x8C1A,words);l=texture(w,h,0x881A);out=texture(w,h,0x881A);meta=texture(w,h,0x881A);hist=texture(w,h,0x881A)
    for i,t in enumerate(at):fboTex(fbo,0x8CE0+i,t,0)
    fboTex(fbo,0x8D00,d,0);fboDraw(fbo,3,(U*3)(0x8CE0,0x8CE1,0x8CE2));assert fboCheck(fbo,0x8D40)==0x8CD5
    bindFbo(0x8D40,fbo);viewport(0,0,w,h);enable(0x0B71);disable(0x0BE2);disable(0x0B44);depthFunc(0x0201);depthMask(1);colorMask(1,1,1,1)
    for i in range(3):clearBuffer(0x1800,i,(F*4)(0,0,0,0))
    clearBuffer(0x1801,0,(F*1)(1))
    rectangle(op,(-1,-1,0,1),.9,[.18,.24,.31],0,0,n,phase);rectangle(op,(0,-1,1,1),.75,[.54,.48,.21],0,0,n,phase)
    copy(d,0x0DE1,0,0,0,0,od,0x0DE1,0,0,0,0,w,h,1)
    clearTex(m,0,0x8D94,0x1405,C.byref(U(0)));barrier(0xffffffff)
    if n>1:
        colorMask(0,0,0,0);depthMask(0);bindImage(0,m,0,1,0,0x88BA,0x8236)
        for rect,z,c,a,slot in objs:rectangle(v5cov if version==5 else cov_depth if anchored else cov,rect,z,c,a,slot,n,phase)
        barrier(0xffffffff);colorMask(1,1,1,1);depthMask(1);bindTex(4,m)
        # reverse order verifies the allocation does not depend on draw order
        for rect,z,c,a,slot in reversed(objs):rectangle(v5cap if version==5 else cap_depth if anchored else cap,rect,z,c,a,slot,n,phase)
    barrier(0xffffffff);bindFbo(0x8D40,0)
    albedo=read(at[0],w,h);normal=read(at[1],w,h);pos=read(at[2],w,h);mask=read(m,w,h,typ=np.uint32,words=words)
    lit=np.ascontiguousarray(albedo);lit[:,:,3]=normal[:,:,3]
    if real_lighting:
        use(lighting)
        for i,t in enumerate(at):bindTex(i,t)
        bindImage(0,l,0,0,0,0x88B9,0x881A)
        uniform3(location(lighting,b'uEye'),0.,0.,3.);seti(lighting,'uLightCount',int(real_lighting) if type(real_lighting)==int else 12)
        dispatch((w*h+255)//256,1,1);barrier(0xffffffff)
        shaded=read(l,w,h)
        assert np.isfinite(shaded).all() and np.max(np.abs(shaded[:,:,3]-lit[:,:,3]))<.001
    else:sub2(l,0,0,0,w,h,0x1908,0x1406,lit.ctypes.data)
    if history is not None: sub2(hist,0,0,0,w,h,0x1908,0x1406,history.ctypes.data)
    resolve=(v5ordered if mode&2 else v5weighted) if version==5 else (p_binned if mode&4 else p_ordered if mode&2 else p)
    use(resolve)
    for i,t in enumerate([l,d,m,at[2],od,hist]):bindTex(i,t)
    bindImage(0,out,0,0,0,0x88B9,0x881A);bindImage(1,meta,0,0,0,0x88B9,0x881A)
    seti(resolve,'uKernel',n);seti(resolve,'uHistoryFrames',frames);dispatch((w+7)//8,(h+7)//8,1);barrier(0xffffffff)
    if measure is not None:
        finish()
        for _ in range(2):dispatch((w+7)//8,(h+7)//8,1);barrier(0xffffffff);finish()
        samples=[]
        for _ in range(7):
            start=time.perf_counter_ns();dispatch((w+7)//8,(h+7)//8,1);barrier(0xffffffff);finish();samples.append((time.perf_counter_ns()-start)/1e6)
        measure.append(statistics.median(samples))
    image=read(out,w,h);md=read(meta,w,h);assert error()==0,'GL error'
    for t in [*at,d,od,m,l,out,meta,hist]:deleteTex(1,C.byref(t))
    gl('glDeleteFramebuffers',None,I,C.POINTER(U))(1,C.byref(fbo))
    return image,md,mask,pos,lit

def legacy_result(n,objs,mask,ref):
    # Old fixed-slot capture emulated at exact pixel centers, old actual compute shader.
    lt=np.zeros((h,w,4),np.float32);lt[:,:,:3]=bg;dp=bgdepth[:,:,0].copy()
    for rect,z,c,a,slot in objs:
        if slot>=n*n:continue
        covered=(mask&(np.uint64(1)<<np.uint64(slot)))!=0
        sel=covered & ((x%n+y%n*n)==slot);lt[sel,:3]=c;lt[sel,3]=a;dp[sel]=z*.5+.5
    ms=np.stack([mask.astype(np.uint32),(mask>>np.uint64(32)).astype(np.uint32)])
    ts=[texture(w,h,0x881A),texture(w,h,0x822E),texture(w,h,0x8236,0x8C1A,2),texture(w,h,0x881A),texture(w,h,0x881A)]
    sub2(ts[0],0,0,0,w,h,0x1908,0x1406,lt.ctypes.data);sub2(ts[1],0,0,0,w,h,0x1903,0x1406,dp.ctypes.data);sub3(ts[2],0,0,0,0,w,h,2,0x8D94,0x1405,ms.ctypes.data)
    use(legacy)
    for i in range(3):bindTex(i,ts[i])
    for i in range(2):bindImage(i,ts[3+i],0,0,0,0x88B9,0x881A)
    seti(legacy,'uKernel',n);seti(legacy,'uMode',1);tiles=((w+n-1)//n)*((h+n-1)//n);pg=64//(n*n);dispatch((tiles+pg-1)//pg,1,1);barrier(0xffffffff)
    im=read(ts[3],w,h);md=read(ts[4],w,h)
    for t in ts:deleteTex(1,C.byref(t))
    return float(np.sqrt(np.mean((im[:,:,:3]-ref)**2))),float(np.sqrt(np.mean((md[:,:,0]-(1-reftrans))**2)))

rows=[]
for count in [1,4,12,24]:
    objs=scene(count);refmask,reftrans,ref,refweighted=expected_scene(objs)
    for n in [2,3,4,8]:
        oldrmse,oldalpha=legacy_result(n,objs,refmask,ref)
        for mode in [0,2]:
            image,md,mask,pos,lit=run_actual(n,objs,0,mode)
            actualmask=mask[0].astype(np.uint64)|(mask[1].astype(np.uint64)<<np.uint64(32))
            assert np.array_equal(actualmask,refmask),(count,n,np.count_nonzero(actualmask!=refmask))
            assert np.max(np.abs(md[:,:,0]-(1-reftrans)))<.0015,(count,n)
            assert np.max(np.abs(image[refmask==0,:3]-bg[refmask==0]))<.001,(count,n)
            ids=(np.rint(pos[:,:,3]).astype(int)-1)&63;visible=set(ids[(ids>0)&(pos[:,:,3]>1)].tolist())
            if mode==0: assert visible==set(range(1,count+1)),(count,n,visible)
            rmse=float(np.sqrt(np.mean((image[:,:,:3]-ref)**2)));ar=float(np.sqrt(np.mean((md[:,:,0]-(1-reftrans))**2)));completeness=float(np.mean(md[:,:,1][refmask!=0]));missing=float(np.mean(md[:,:,1][refmask!=0]==0))
            rows.append([count,n,'weighted' if mode==0 else 'depth-anchored',rmse,ar,completeness,missing,len(visible),oldrmse,oldalpha]);print('PASS raster/resolve',rows[-1])
        if n==2:
            hist=None
            for phase in range(16):hist,md,_,_,_=run_actual(n,objs,phase,1,hist,phase)
            rmse=float(np.sqrt(np.mean((hist[:,:,:3]-ref)**2)));rows.append([count,n,'weighted-temporal16',rmse,ar,float(np.mean(md[:,:,1][refmask!=0])),float(np.mean(md[:,:,1][refmask!=0]==0)),count,oldrmse,oldalpha]);print('PASS temporal',rows[-1])
# A fully opaque front transparent-class surface must hide the rear layers in the
# visibility-weighted variant. Also exercise the high mask word (ID 63).
rect=(-.8,-.8,.8,.8);front=(rect,-.7,[1.,0.,0.],1.,1);back=(rect,.1,[0.,1.,0.],.8,63)
image,md,mask,pos,_=run_actual(2,[front,back],mode=2)
assert np.max(np.abs(image[10:-10,10:-10,:3]-[1,0,0]))<.001
assert np.min(md[10:-10,10:-10,0])==1 and np.any(mask[1]&(1<<31))
image,md,_,_,_=run_actual(2,scene(4),mode=2,real_lighting=True)
assert np.isfinite(image).all()
print('PASS opaque front occlusion, high mask word and actual deferred lighting smoke')
# Kernel 1 = opaque baseline, no coverage writes.
image,md,_,_,_=run_actual(1,scene(4));assert np.max(np.abs(image[:,:,:3]-bg))<.001 and np.max(md[:,:,0])==0
outpath=Path(__file__).resolve().parents[1]/'results/verification/depth_anchored_scene.csv';outpath.parent.mkdir(parents=True,exist_ok=True)
with outpath.open('w',newline='') as f:
    wr=csv.writer(f);wr.writerow(['layers','kernel','method','rgb_rmse_vs_sorted','alpha_rmse','mean_sample_completeness','no_sample_fraction','captured_surface_count','legacy_edge_rgb_rmse','legacy_edge_alpha_rmse']);wr.writerows(rows)
print('PASS all raster, coverage, overflow, resolve and static temporal checks; results',outpath)

# Additional tests: constant 0.55 opacity, slanted / intersecting planes,
# actual local depth rank, both v5 and v6, static temporal. Software timings
# are explicitly NOT discrete-GPU timings and include dispatch + synchronization.
def stress_reference(objects):
    zs=[]; alphas=[]; colors=[]; ids=[]
    mask=np.zeros((h,w),np.uint64)
    for rect,z,c,a,slot in objects:
        xx,yy,xx1,yy1=rect;Z=np.full((h,w),z) if np.isscalar(z) else z[0]+z[1]*X+z[2]*Y
        inside=(X>=xx)&(X<xx1)&(Y>=yy)&(Y<yy1)&(Z*.5+.5<bgdepth[:,:,0]);mask[inside]|=np.uint64(1)<<np.uint64(slot)
        zs.append(np.where(inside,Z,2.0));alphas.append(np.where(inside,a,0.0));colors.append(c);ids.append(slot)
    zs=np.array(zs);alphas=np.array(alphas);colors=np.array(colors);ids=np.array(ids)
    order=np.argsort(zs,axis=0,kind='stable');sa=np.take_along_axis(alphas,order,axis=0);T=np.prod(1-sa,axis=0)
    rgb=bg.astype(np.float64).copy()
    for i in range(len(objects)-1,-1,-1):
        a=sa[i,:,:,None];rgb=rgb*(1-a)+colors[order[i]]*a
    aw=np.sum(alphas,axis=0);weighted=np.einsum('lhw,lc->hwc',alphas,colors)/np.maximum(aw[:,:,None],1e-10)*(1-T[:,:,None])+bg*T[:,:,None]
    first=np.where(sa[0]>0,ids[order[0]],0);second=np.where(sa[1]>0,ids[order[1]],0)
    # Exclude very close/tied ranks when checking quantized depth identity.
    zs=np.take_along_axis(zs,order,axis=0);stable=(zs[1]-zs[0]>2e-6)&(zs[2]-zs[1]>2e-6)
    return mask,T,rgb,weighted,first,second,stable

rng2=np.random.default_rng(987)
colors=rng2.uniform(.05,.95,(24,3))
flat=[((-.84+.045*(i%4),-.83+.04*(i%5),.84-.035*(i%3),.82-.035*(i%4)),-.78+i*.06,colors[i],.55,i+1) for i in range(24)]
slanted=[(r,(z, .25*np.sin(i*1.72), .17*np.cos(i*1.37)),c,a,slot) for i,(r,z,c,a,slot) in enumerate(flat)]
lowalpha=[(r,z,c,.15,slot) for r,z,c,a,slot in slanted]
stress=[]
for name,objects in [('flat-055',flat),('slanted-055',slanted),('slanted-015',lowalpha)]:
    refmask,refT,refRGB,refWeighted,first,second,stable=stress_reference(objects)
    covered=refmask!=0
    for n in (2,3):
      for version in (5,6):
        for mode in ((0,2,4) if version==6 else (0,2)):
          image,md,mask,pos,lit=run_actual(n,objects,mode=mode,version=version)
          actualmask=mask[0].astype(np.uint64)|(mask[1].astype(np.uint64)<<np.uint64(32));assert np.array_equal(actualmask,refmask)
          assert np.max(np.abs(image[~covered,:3]-bg[~covered]))<.001
          assert np.max(np.abs(md[:,:,0]-(1-refT)))<.0015
          if version==6 and mode==2:
            id0=np.where(mask[3]!=0,64-(mask[3]&63),0);id1=np.where(mask[4]!=0,64-(mask[4]&63),0)
            valid=stable&covered;assert np.array_equal(id0[valid],first[valid]);assert np.array_equal(id1[valid],second[valid])
          target=refRGB if mode!=0 else refWeighted
          err=np.sqrt(np.mean((image[:,:,:3]-target)**2));sortederr=np.sqrt(np.mean((image[:,:,:3]-refRGB)**2))
          row=[name,n,version,'binned' if mode==4 else 'visibility' if mode==2 else 'weighted',float(err),float(sortederr),float(np.sqrt(np.mean((md[:,:,0]-(1-refT))**2)))];stress.append(row);print('PASS stress',row)
    if name!='slanted-015':
        hist=None
        for phase in range(16):hist,md,_,_,_=run_actual(3,objects,phase=phase,mode=3,history=hist,frames=phase)
        row=[name,3,6,'visibility-temporal16',float(np.sqrt(np.mean((hist[:,:,:3]-refRGB)**2))),float(np.sqrt(np.mean((hist[:,:,:3]-refRGB)**2))),float(np.sqrt(np.mean((md[:,:,0]-(1-refT))**2)))];stress.append(row);print('PASS stress',row)
with (outpath.parent/'stress_scene.csv').open('w',newline='') as f:
    wr=csv.writer(f);wr.writerow(['scene','kernel','version','method','rgb_rmse_vs_own_reference','rgb_rmse_vs_sorted','alpha_rmse']);wr.writerows(stress)
# Binned temporal accumulation and opaque-only negative controls.
refmask,refT,refRGB,_,_,_,_=stress_reference(lowalpha)
hist=None
for phase in range(16):hist,md,_,_,_=run_actual(3,lowalpha,phase=phase,mode=5,history=hist,frames=phase)
assert np.isfinite(hist).all() and np.max(np.abs(hist[refmask==0,:3]-bg[refmask==0]))<.001
print('PASS binned temporal16 RMSE',float(np.sqrt(np.mean((hist[:,:,:3]-refRGB)**2))))
for mode in (2,4):
    im,md,_,_,_=run_actual(1,slanted,mode=mode)
    assert np.max(np.abs(im[:,:,:3]-bg))<.001 and np.max(md[:,:,0])==0
print('PASS anchored/binned opaque-only control')
# Actual 256-light pass smoke, no claim of reference RGB accuracy in this test.
image,md,_,_,_=run_actual(3,slanted,mode=2,real_lighting=256);assert np.isfinite(image).all();print('PASS 256-light deferred smoke')
# Larger software-only test of the resolve stage, same input complexity.
w,h=320,240;y,x=np.mgrid[0:h,0:w];X=2*(x+.5)/w-1;Y=2*(y+.5)/h-1
bg=np.zeros((h,w,3),np.float32);bg[:]=[.18,.24,.31];bg[:,w//2:]=[.54,.48,.21]
bgdepth=np.full((h,w,1),.95,np.float32);bgdepth[:,w//2:]=.875
perf=[]
for version in (5,6):
    for mode in ((0,2,4) if version==6 else (0,2)):
        timings=[];run_actual(3,slanted,mode=mode,version=version,measure=timings)
        row=[version,'binned' if mode==4 else 'visibility' if mode==2 else 'weighted',timings[0]];perf.append(row);print('SOFTWARE resolve median ms',row)
with (outpath.parent/'software_resolve.csv').open('w',newline='') as f:
    wr=csv.writer(f);wr.writerow(['version','method','software_dispatch_sync_median_ms_320x240']);wr.writerows(perf)
