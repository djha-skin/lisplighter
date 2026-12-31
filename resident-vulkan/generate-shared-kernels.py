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
def prefetch_pipeline(source):
    # Prime one A/B pair, then issue one next pair before consuming the
    # previous pair, and finally drain. Never issue beyond the real K.
    source=replace_once(source,"mov(reg_k, reg_Q)","sub(reg_k, reg_Q, 1)")
    lines=source.splitlines(True)
    i=next(i for i,l in enumerate(lines) if l.strip()=="with loop as lk:")
    first=next(j for j in range(i+1,len(lines)) if lines[j].strip()=="nop(sig=ldtmu(r0))")
    end=next(j for j in range(first,len(lines)) if lines[j].strip()=='sub(reg_k, reg_k, 1, cond="pushz")')
    branch_end=end+5
    assert lines[end+1].strip()=='lk.b(cond="anyna")'
    issue=lines[i+1:first]; compute=lines[first:end]; branch=lines[end:branch_end]
    # Byte displacement of each SIMD lane is invariant for both inputs.
    assert issue[0].strip()=="eidx(r0)" and issue[1].strip()=="shl(r1, r0, 2)"
    issue=[l.replace("add(r1, r1, reg_A_cur)","add(r1, r2, reg_A_cur)").replace("add(r1, r1, reg_B_cur)","add(r1, r2, reg_B_cur)") for l in issue if l.strip() not in ("eidx(r0)","shl(r1, r0, 2)")]
    pad0=lines[i][:len(lines[i])-len(lines[i].lstrip())]
    # r2 is unused in the reviewed kernel; compute once per output tile.
    prime_offset=[pad0+"eidx(r2)\n",pad0+"shl(r2, r2, 2)\n"]
    def dedent(ls): return [l[4:] if l.strip() else l for l in ls]
    # Schedule the last rotate/multiply-add/add in the three mandatory
    # branch delay slots. The K flag is set before branching; these
    # arithmetic instructions do not modify it and run on either path.
    while compute and not compute[-1].strip(): compute.pop()
    tail=compute[-1]
    assert tail.strip()=="fadd(rf15, rf15, r3)"
    loop_compute=[l.replace("range(1, 16)", "range(1, 15)") for l in compute[:-1]]
    assert any("range(1, 15)" in l for l in loop_compute)
    pad=tail[:len(tail)-len(tail.lstrip())]
    delay=[pad+"rotate(r5rep, r0, -15)\n",pad+"fadd(rf14, rf14, r3).fmul(r3, r5, r4)\n",tail]
    return "".join(lines[:i]+prime_offset+dedent(issue)+lines[i:i+1]+issue+loop_compute+branch[:2]+delay+dedent(compute)+lines[branch_end:])
for name,source,sha,symbol in [
    ("overwrite",overwrite,"a1cab929623746fd77c93ea8d64175330cfb02cc00b6289f0eb093c3689b12a7","ll_qpu_contiguous_kernel"),
    ("batched",batch,"d50d01c51ea2cc5b14abf6f148adb98ba4e2bd63ab9a717c8dfb62835a0bdf31","ll_qpu_batched_kernel"),
    ("prefetch",prefetch_pipeline(overwrite),"6e52fdcdb703fb270931497c07d48f7a04904ae1043f37bf90005a5c6a8e7307","ll_qpu_prefetch_kernel"),
    ("batch-prefetch",prefetch_pipeline(batch),"09ef81ce3176bc14c289e001ad05ecd1753afdd051b70f9d6aae6068b1aa84f5","ll_qpu_batch_prefetch_kernel")]:
    with tempfile.TemporaryDirectory() as tmp:
        file=pathlib.Path(tmp)/"sgemm.py";file.write_text(source)
        spec=importlib.util.spec_from_file_location("sgemm",file);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        data=b"".join(struct.pack("<Q",word) for word in assemble(mod.qpu_sgemm_rnn_naive,8))
    assert hashlib.sha256(data).hexdigest()==sha,(name,hashlib.sha256(data).hexdigest())
    lines=["    "+", ".join(f"0x{x:02x}" for x in data[i:i+16])+"," for i in range(0,len(data),16)]
    header="/* MIT derivative of Idein packed QPU kernel: "+name+". SHA256: "+sha+". */\nstatic const unsigned char "+symbol+"[] = {\n"+"\n".join(lines)+"\n};\n"
    pathlib.Path(f"sgemm-{name}-kernel.h").write_text(header)
    print(name,sha)
