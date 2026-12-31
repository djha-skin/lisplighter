"""End-to-end GPU-only DMA-BUF handoff test: Vulkan -> QPU -> Vulkan."""
import ctypes as C,pathlib,numpy as np
root=pathlib.Path(__file__).resolve().parent
shaderdir=root/"shaders"
lib=C.CDLL(str(root/'libresident_vulkan.so'))
ptr=C.c_void_p;u32=C.c_uint32;F=C.POINTER(C.c_float);U=C.POINTER(u32)
lib.ll_rv_create_shared.argtypes=[C.c_char_p,u32,C.POINTER(ptr)]
lib.ll_rv_error.restype=C.c_char_p
lib.ll_rv_device.argtypes=[ptr];lib.ll_rv_device.restype=C.c_char_p
for f in ('ll_rv_begin','ll_rv_end','ll_rv_destroy','ll_rv_profile'):getattr(lib,f).argtypes=[ptr]
for f in ('ll_rv_write','ll_rv_read'):getattr(lib,f).argtypes=[ptr,u32,F,u32]
lib.ll_rv_dispatch.argtypes=[ptr,u32,U,u32,u32,u32]
lib.ll_rv_qpu_gemm_batch.argtypes=[ptr,u32,u32,u32,u32,u32,u32,u32]
def check(rc):
 if rc: raise RuntimeError(lib.ll_rv_error().decode())
ctx=ptr();check(lib.ll_rv_create_shared(str(shaderdir).encode(),16,C.byref(ctx)))
print("Device",lib.ll_rv_device(ctx).decode(),flush=True)
rng=np.random.default_rng(5)
def write(offset,a):
 a=np.ascontiguousarray(a,dtype='f4');check(lib.ll_rv_write(ctx,offset,a.ctypes.data_as(F),a.size))
def read(offset,shape):
 a=np.empty(shape,dtype='f4');check(lib.ll_rv_read(ctx,offset,a.ctypes.data_as(F),a.size));return a
def cmd(op,p,x,y=1,z=1):check(lib.ll_rv_dispatch(ctx,op,(u32*16)(*p,*([0]*(16-len(p)))),x,y,z))
try:
 for heads,m,k,n in [(8,64,24,64),(16,64,64,32),(32,64,24,64)]:
  a=rng.normal(size=(heads,m,k)).astype('f4');b=rng.normal(size=(heads,k,n)).astype('f4')
  write(0,a);write(262144,b);write(786432,np.full((heads,m,n),np.nan,dtype="f4"))
  check(lib.ll_rv_begin(ctx))
  cmd(9,[0,524288,heads*m,k,0,0],(k+3)//4,heads*m//16)
  check(lib.ll_rv_qpu_gemm_batch(ctx,524288,262144,786432,m,k,n,heads))
  cmd(1,[786432,0,1048576,heads*m*n,2,0,np.float32(2).view('u4').item()],(heads*m*n+127)//128)
  check(lib.ll_rv_end(ctx))
  y=read(1048576,(heads,m,n));expected=2*(a@b);err=float(np.max(np.abs(y-expected)))
  print("batched QPU",heads,m,k,n,"max error",err,flush=True);assert err<1e-4
 lib.ll_rv_profile(ctx)
finally:lib.ll_rv_destroy(ctx)
