"""Specialized element pipelines: independent numerical checks including packed layouts."""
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
 for rows,width in ((16,13),(32,24),(16,192),(17,17)):
  count=rows*width;stride=width+5
  x=rng.normal(size=(rows,width)).astype('f4');y=rng.normal(size=(rows,width)).astype('f4')
  bias=rng.normal(size=width).astype('f4');pad=rng.normal(size=(rows,stride)).astype('f4')
  up=rng.normal(size=(rows,width)).astype('f4')
  for op in range(8):
   if op==4:write(0,np.concatenate((x,up),axis=1))
   else:write(0,x)
   write(15000,bias if op==1 else pad if op==7 else y)
   expect=[x+y,x+bias,x*np.float32(0.37),None,x/(1+np.exp(-x))*up,x*np.float32(0.37)+y,np.zeros_like(x),x+pad[:,:width]][op]
   if op==3:
    import math
    expect=(.5*x*(1+np.vectorize(math.erf)(x/np.sqrt(2)))).astype('f4')
   for packed in (0,1) if rows%16==0 else (0,):
    check(lib.ll_rv_begin(ctx))
    cmd(1,[0,15000,30000,count,op,width,bits(.37),stride,packed],(count+127)//128)
    check(lib.ll_rv_end(ctx))
    out=read(30000,(count,))
    if packed:out=out.reshape(rows//16,width,16).transpose(0,2,1).reshape(rows,width)
    else:out=out.reshape(rows,width)
    err=np.max(np.abs(out-expect))
    assert err<3e-5,(rows,width,op,packed,err)
  print("element",rows,width,"all operations/layouts passed")
finally:lib.ll_rv_destroy(ctx)
