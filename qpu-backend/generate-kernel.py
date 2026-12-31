#!/usr/bin/env python3
"""Regenerate the reviewed embedded kernel from the pinned public MIT example.
Requires an existing verified clone of Idein/py-videocore6 at
175741a389348a739a7d2bf559b9d302d7e390a9 and its dev dependencies.
This is a build-time utility only, never used by Lisp inference."""
import hashlib
import importlib.util
from pathlib import Path
import struct
import sys
import tempfile

root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root / "src"))
from videocore6.assembler import assemble
packed = "--contiguous" in sys.argv
args = [x for x in sys.argv[2:] if x != "--contiguous"]
source = root / "examples" / "sgemm.py"
with tempfile.TemporaryDirectory() as temp:
    if packed:
        text = source.read_text()
        replacements = [
            ("reg_k = rf48", "reg_k = rf48\n    reg_A_step = rf49"),
            ("    add(r0, reg_P, 15)", "    shl(reg_A_step, 4, 4)\n    add(r0, reg_P, 15)"),
            ("umul24(r1, r0, reg_A_stride)\n                add(r1, r1, reg_A_cur).add(reg_A_cur, reg_A_cur, 4)",
             "shl(r1, r0, 2)\n                add(r1, r1, reg_A_cur).add(reg_A_cur, reg_A_cur, reg_A_step)"),
        ]
        for old, new in replacements:
            assert old in text
            text = text.replace(old, new, 1)
        source = Path(temp) / "sgemm.py"
        source.write_text(text)
    spec = importlib.util.spec_from_file_location("sgemm", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    words = assemble(module.qpu_sgemm_rnn_naive, 8)
data = b"".join(struct.pack("<Q", x) for x in words)
expected = ("dd1a2c14bc6d275aed9382dbbc5cd42dda36907937a11ee0a3a1bb83e7799cfd" if packed else "18cfc0d2348eda2b6fa74d32a676425a1893347b9e40966a351d39625445f966")
assert hashlib.sha256(data).hexdigest() == expected, "Kernel differs from reviewed code"
print("Verified kernel SHA256", expected)
Path(args[0] if args else ("sgemm-contiguous-vc6.bin" if packed else "sgemm-vc6.bin")).write_bytes(data)
