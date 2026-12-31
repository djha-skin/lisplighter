"""Exact attention head split and packed transpose with padded input."""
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
 for batch in (1,2,3):
  for width in (288,320):
   src=rng.normal(size=(batch,64,width)).astype('f4')
   write(0,src)
   for part in range(3):
    count=batch*4*64*24
    check(lib.ll_rv_begin(ctx))
    cmd(3,[part*96,100000,count,batch,4,64,24,64*width,24,width,1],(count+127)//128)
    check(lib.ll_rv_end(ctx))
    ref=src[:,:,part*96:part*96+96].reshape(batch,64,4,24).transpose(0,2,1,3)
    assert np.array_equal(read(100000,ref.shape),ref)
  a=rng.normal(size=(batch,4,64,32)).astype('f4');write(0,a)
  count=batch*64*4*24
  check(lib.ll_rv_begin(ctx))
  cmd(3,[0,100000,count,batch,64,4,24,8192,32,2048,1,1,96],(count+127)//128)
  check(lib.ll_rv_end(ctx))
  ref=a[:,:,:,:24].transpose(0,2,1,3).reshape(batch*64,96)
  packed=read(100000,(batch*4,96,16)).transpose(0,2,1).reshape(batch*64,96)
  assert np.array_equal(packed,ref)
  print('exact qkv/attention transpose batch',batch)
finally:lib.ll_rv_destroy(ctx)
