"""Small verified resident graph. NumPy used only in test, never inference."""
import ctypes as C, pathlib, sys
import numpy as np
root=pathlib.Path(__file__).resolve().parent
lib=C.CDLL(str(root/'libresident_vulkan.so'))
ptr=C.c_void_p;u32=C.c_uint32;F=C.POINTER(C.c_float);U=C.POINTER(u32)
lib.ll_rv_create.argtypes=[C.c_char_p,u32,C.POINTER(ptr)]
lib.ll_rv_error.restype=C.c_char_p
lib.ll_rv_device.argtypes=[ptr];lib.ll_rv_device.restype=C.c_char_p
for f in ('ll_rv_begin','ll_rv_end','ll_rv_destroy','ll_rv_profile'):getattr(lib,f).argtypes=[ptr]
for f in ('ll_rv_write','ll_rv_read'):getattr(lib,f).argtypes=[ptr,u32,F,u32]
lib.ll_rv_dispatch.argtypes=[ptr,u32,U,u32,u32,u32]
def check(rc):
 if rc: raise RuntimeError(lib.ll_rv_error().decode())
ctx=ptr();check(lib.ll_rv_create(str(root/'shaders').encode(),2,C.byref(ctx)))
print(lib.ll_rv_device(ctx).decode())
rng=np.random.default_rng(2)
def write(offset,a):
 a=np.ascontiguousarray(a,dtype='f4');check(lib.ll_rv_write(ctx,offset,a.ctypes.data_as(F),a.size))
def read(offset,shape):
 a=np.empty(shape,dtype='f4');check(lib.ll_rv_read(ctx,offset,a.ctypes.data_as(F),a.size));return a
def cmd(op,p,x,y=1,z=1):check(lib.ll_rv_dispatch(ctx,op,(u32*16)(*p,*([0]*(16-len(p)))),x,y,z))
def bits(x):return np.float32(x).view(np.uint32).item()
try:
 a=rng.normal(size=(2,5,11)).astype('f4');b=rng.normal(size=(11,13)).astype('f4');bias=rng.normal(size=13).astype('f4')
 gain=rng.normal(size=13).astype('f4')
 write(0,a);write(128,b);write(300,bias);write(320,gain)
 check(lib.ll_rv_begin(ctx))
 cmd(0,[0,128,400,5,11,13,55,0,65,0],1,1,2)
 cmd(1,[400,300,400,130,1,13],2)
 cmd(2,[400,320,300,600,13,1,bits(1e-5)],10)
 cmd(2,[600,0,0,800,13,2],10)
 cmd(3,[800,1000,130,2,13,5,1,65,1,13,0],2)
 cmd(4,[800,1200,10,13],1)
 check(lib.ll_rv_end(ctx))
 x=a@b+bias;ref=(x-x.mean(-1,keepdims=True))/np.sqrt(x.var(-1,keepdims=True)+1e-5)*gain+bias
 e=np.exp(ref-ref.max(-1,keepdims=True));prob=e/e.sum(-1,keepdims=True)
 for name,off,expected in [('linear',400,x),('norm',600,ref),('softmax',800,prob),('transpose',1000,prob.transpose(0,2,1)),('mean',1200,prob.mean(-1))]:
  y=read(off,expected.shape);err=np.max(np.abs(y-expected));print(name,err);assert err<2e-5
 lib.ll_rv_profile(ctx)
finally:lib.ll_rv_destroy(ctx)
