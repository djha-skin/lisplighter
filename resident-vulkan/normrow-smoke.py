"""RMSNorm, LayerNorm and softmax all packed layouts, including odd widths."""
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
 for cols in (1,3,13,16,24,32,64,96,101):
  rows=64
  a=rng.normal(size=(rows,cols)).astype('f4')
  gain=rng.normal(size=cols).astype('f4');bias=rng.normal(size=cols).astype('f4')
  write(0,a);write(8000,gain);write(8200,bias)
  for kind in (0,1,2):
   if kind==2:
    e=np.exp(a-a.max(-1,keepdims=True));ref=e/e.sum(-1,keepdims=True)
   elif kind==1:
    q=a-a.mean(-1,keepdims=True);ref=q/np.sqrt((q*q).mean(-1,keepdims=True)+1e-5)*gain+bias
   else:ref=a/np.sqrt((a*a).mean(-1,keepdims=True)+1e-5)*gain
   for mode in (0,1,2,3):
    check(lib.ll_rv_begin(ctx))
    cmd(6,[0,8000,8200,10000,cols,kind,bits(1e-5),rows,mode,20000,64],1)
    check(lib.ll_rv_end(ctx))
    raw=read(10000,(rows*cols,))
    if mode==1:out=raw.reshape(rows//16,cols,16).transpose(0,2,1).reshape(rows,cols)
    elif mode==2:out=raw.reshape(rows//64,cols,64).transpose(0,2,1).reshape(rows,cols)
    else:out=raw.reshape(rows,cols)
    err=np.max(np.abs(out-ref));assert err<2e-5,(cols,kind,mode,err)
    if mode==3:
     duplicate=read(20000,(rows//16,cols,16)).transpose(0,2,1).reshape(rows,cols)
     assert np.array_equal(duplicate,out)
  print('normrow width',cols,'all 12 operation/layout combinations passed')
finally:lib.ll_rv_destroy(ctx)
