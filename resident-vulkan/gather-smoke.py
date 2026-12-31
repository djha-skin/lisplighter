"""Generic resident last-axis gather conformance (requires actual Vulkan GPU)."""
import ctypes as C, pathlib
D=pathlib.Path(__file__).resolve().parent
lib=C.CDLL(str(D/"libresident_vulkan.so"))
U=C.c_uint32; P=C.c_void_p; F=C.c_float
lib.ll_rv_create.argtypes=[C.c_char_p,U,C.POINTER(P)]
lib.ll_rv_destroy.argtypes=[P];lib.ll_rv_error.restype=C.c_char_p
lib.ll_rv_write.argtypes=[P,U,C.POINTER(F),U]
lib.ll_rv_read.argtypes=[P,U,C.POINTER(F),U]
lib.ll_rv_begin.argtypes=[P];lib.ll_rv_end.argtypes=[P]
lib.ll_rv_dispatch.argtypes=[P,U,C.POINTER(U),U,U,U]
def checked(rc):
    if rc: raise RuntimeError(lib.ll_rv_error())
handle=P()
checked(lib.ll_rv_create(str(D/"shaders").encode(),1,C.byref(handle)))
try:
    src=(F*12)(*range(12));indices=(F*5)(3,1,4,0,3);output=(F*15)()
    checked(lib.ll_rv_write(handle,0,src,12));checked(lib.ll_rv_write(handle,16,indices,5))
    checked(lib.ll_rv_begin(handle))
    # Reject alias before recording the valid gather.
    alias=(U*16)(0,16,0,3,4,5)
    assert lib.ll_rv_dispatch(handle,11,alias,1,1,1)!=0
    params=(U*16)(0,16,32,3,4,5)
    checked(lib.ll_rv_dispatch(handle,11,params,1,1,1));checked(lib.ll_rv_end(handle))
    checked(lib.ll_rv_read(handle,32,output,15))
    assert list(output)==[3,1,0,0,3,7,5,0,4,7,11,9,0,8,11],list(output)
    print("Resident row gather exact; sentinel, duplicate indices and alias rejection verified.")
finally:lib.ll_rv_destroy(handle)
