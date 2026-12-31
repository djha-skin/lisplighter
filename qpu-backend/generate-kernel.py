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

root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root / "src"))
spec = importlib.util.spec_from_file_location("sgemm", root / "examples" / "sgemm.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
from videocore6.assembler import assemble
words = assemble(module.qpu_sgemm_rnn_naive, 8)
data = b"".join(struct.pack("<Q", x) for x in words)
expected = "18cfc0d2348eda2b6fa74d32a676425a1893347b9e40966a351d39625445f966"
assert hashlib.sha256(data).hexdigest() == expected, "Kernel differs from reviewed code"
print("Verified kernel SHA256", expected)
Path(sys.argv[2] if len(sys.argv) > 2 else "sgemm-vc6.bin").write_bytes(data)
