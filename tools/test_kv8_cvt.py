"""Exhaustive check of the 8-bit decode kernel's widening sequences (ink2/kv8attn.py: _CVT_ASM, the packed fixed-point
unpack, where an assembler knows it, and _CVT32_ASM, the fp32 sequence) outside the kernel: every code x every
exponent byte x every group position, against the torch reference (kv8.decode_ref: code x 2^(byte - 127) in fp32,
rounded to bf16). The unpack must be exact for exponent bytes up to 248, the fp32 sequence for 1 to 231 (the store
writes 1 to 249; keys and values of a model sit near 127).
   In the serving image, with this repository mounted, on one GPU:
     python3 -I tools/test_kv8_cvt.py
   (TRITON_PTXAS_BLACKWELL_PATH=/usr/local/cuda/bin/ptxas gives the serving process's assembler.)"""
import os
import sys

os.environ["INK2_KV_BITS"] = "8"
os.environ["INK2_KV8_SCHEME"] = "int8_32"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the repository
import torch  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402
from triton.backends.nvidia.compiler import get_ptxas  # noqa: E402

from ink2 import kv8, kv8attn  # noqa: E402

major, minor = torch.cuda.get_device_capability()
ARCH = 10 * major + minor
unpack, ptxas = kv8attn._assembler(ARCH)
print(f"process assembler: ptxas {get_ptxas(ARCH).version} ({get_ptxas(ARCH).path}); the kernel: "
      f"{'unpack' if unpack else 'fp32 sequence'}, assembled by {ptxas or 'the process assembler'}")
# name -> (sequence, its assembler, lowest and highest exponent byte that must be exact)
ASM = {"fp32": (kv8attn._CVT32_ASM.value, None, 1, 231)}
if unpack:
    ASM["unpack"] = (kv8attn._CVT_ASM.value, ptxas, 0, 248)
CON = kv8attn._CVT_CON.value


@triton.jit
def _widen(Codes, Ew, Out, D: tl.constexpr, ASM_: tl.constexpr, CON_: tl.constexpr):
    """8 consecutive values of a row per thread (one instance of the sequence), as in the kernel"""
    i = tl.program_id(0) * 256 + tl.arange(0, 256)
    d = i % D
    raw = tl.load(Codes + i)
    ew = tl.load(Ew + i // D)
    g = (d // (D // 4)) * 0x11
    x = tl.inline_asm_elementwise(ASM_, CON_, [raw, ew, g], dtype=tl.bfloat16, is_pure=True, pack=8)
    tl.store(Out + i, x)


dev = "cuda"
torch.manual_seed(5)
D = 128
# rows (E, g, j): group g holds codes j * 32 .. j * 32 + 31 with exponent byte E; the other groups random codes and
# random exponent bytes that both sequences convert
E, Gp, J = torch.meshgrid(torch.arange(256), torch.arange(4), torch.arange(8), indexing="ij")
E, Gp, J = E.reshape(-1), Gp.reshape(-1), J.reshape(-1)
R = E.numel()
codes = torch.randint(0, 256, (R, 4, 32), dtype=torch.int64)
eb = torch.randint(21, 232, (R, 4), dtype=torch.int64)
rows = torch.arange(R)
codes[rows, Gp] = J[:, None] * 32 + torch.arange(32)[None, :]
eb[rows, Gp] = E
codes = codes.reshape(R, D).to(torch.uint8).to(dev)
eb = eb.to(torch.uint8).to(dev)
ew = eb.contiguous().view(torch.int32).reshape(R)                # 4 exponent bytes as one little-endian word
ref = kv8.decode_ref(codes, eb)
tested = torch.zeros(R, 4, dtype=torch.bool, device=dev)
tested[rows.to(dev), Gp.to(dev)] = True
tested = tested[:, :, None].expand(R, 4, 32).reshape(R, D)
ok = True
for name, (asm, tool, lo, hi) in ASM.items():
    out = torch.zeros(R, D, dtype=torch.bfloat16, device=dev)
    with kv8attn._ptxas(tool):
        _widen[(R * D // 256,)](codes, ew, out, D=D, ASM_=asm, CON_=CON, num_warps=1)
    torch.cuda.synchronize()
    bad = (out.view(torch.int16) != ref.view(torch.int16)) & ~(out.float().isnan() & ref.float().isnan())
    badE = sorted(set(E.to(dev)[(bad & tested).any(1)].tolist()))
    must = [e for e in badE if lo <= e <= hi]
    other = bool((bad & ~tested).any())
    print(f"{name}: {int(bad.sum())} of {R * D} values differ; exponent bytes with a difference: "
          f"{badE[:8]}{'...' if len(badE) > 8 else ''} ({len(badE)} bytes); differences outside the tested group: "
          f"{other}; bytes in {lo}-{hi} with a difference: {must}", flush=True)
    ok &= not must and not other
print("CVT " + ("PASS" if ok else "FAIL"))
sys.exit(0 if ok else 1)
