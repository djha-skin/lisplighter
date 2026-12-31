#!/usr/bin/env python3
"""Reproduce only the reviewed shared resident QPU variants (MIT).
Use pinned Idein/py-videocore6 175741a389348a739a7d2bf559b9d302d7e390a9.
The upstream packed 16x16 microkernel is retained; only C overwrite and the
outer loop over disjoint batches change. See ../qpu-backend/KERNEL-LICENSE.
"""
import hashlib,importlib.util,pathlib,struct,sys,tempfile
root=pathlib.Path(sys.argv[1]).resolve()
sys.path.insert(0,str(root/"src"))
from videocore6.assembler import assemble
src=(root/"examples/sgemm.py").read_text()
def replace_once(s,old,new):
    assert old in s
    return s.replace(old,new,1)
src=replace_once(src,"reg_k = rf48","reg_k = rf48\n    reg_A_step = rf49")
src=replace_once(src,"    add(r0, reg_P, 15)","    shl(reg_A_step, 4, 4)\n    add(r0, reg_P, 15)")
src=replace_once(src,"umul24(r1, r0, reg_A_stride)\n                add(r1, r1, reg_A_cur).add(reg_A_cur, reg_A_cur, 4)",
                 "shl(r1, r0, 2)\n                add(r1, r1, reg_A_cur).add(reg_A_cur, reg_A_cur, reg_A_step)")
start=src.index("            eidx(r0)\n            shl(r0, r0, 2)\n            add(r1, reg_C_cur, r0)\n            mov(tmua")
end=src.index("            eidx(r0)\n            shl(r0, r0, 2)\n            add(r1, reg_C_cur, r0)\n            for i in range(16):",start)
overwrite=src[:start]+src[end:]
batch=replace_once(overwrite,"reg_A_step = rf49","reg_A_step = rf49\n    reg_batch = rf50\n    reg_A_batch = rf51\n    reg_B_batch = rf52\n    reg_C_batch = rf53")
batch=replace_once(batch,"            reg_beta,\n        ],","            reg_beta,\n            reg_batch,\n            reg_A_batch,\n            reg_B_batch,\n            reg_C_batch,\n        ],")
start=batch.index("    # i=(p+15)/16.")
end=batch.index("    nop(sig=thrsw)\n    nop(sig=thrsw)",start)
batch=batch[:start]+"    with loop as lb:\n"+"".join("    "+line if line.strip() else line for line in batch[start:end].splitlines(True))+"""        add(reg_A_base, reg_A_base, reg_A_batch)
        add(reg_B_base, reg_B_base, reg_B_batch)
        add(reg_C_base, reg_C_base, reg_C_batch)
        sub(reg_batch, reg_batch, 1, cond="pushz")
        lb.b(cond="anyna")
        nop()
        nop()
        nop()

"""+batch[end:]
for name,source,sha,symbol in [
    ("overwrite",overwrite,"a1cab929623746fd77c93ea8d64175330cfb02cc00b6289f0eb093c3689b12a7","ll_qpu_contiguous_kernel"),
    ("batched",batch,"d50d01c51ea2cc5b14abf6f148adb98ba4e2bd63ab9a717c8dfb62835a0bdf31","ll_qpu_batched_kernel")]:
    with tempfile.TemporaryDirectory() as tmp:
        file=pathlib.Path(tmp)/"sgemm.py";file.write_text(source)
        spec=importlib.util.spec_from_file_location("sgemm",file);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        data=b"".join(struct.pack("<Q",word) for word in assemble(mod.qpu_sgemm_rnn_naive,8))
    assert hashlib.sha256(data).hexdigest()==sha,(name,hashlib.sha256(data).hexdigest())
    lines=["    "+", ".join(f"0x{x:02x}" for x in data[i:i+16])+"," for i in range(0,len(data),16)]
    header="/* MIT derivative of Idein packed QPU kernel: "+name+". SHA256: "+sha+". */\nstatic const unsigned char "+symbol+"[] = {\n"+"\n".join(lines)+"\n};\n"
    pathlib.Path(f"sgemm-{name}-kernel.h").write_text(header)
    print(name,sha)
