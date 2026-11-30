"""Permute a bounded head batch of bitmasks into clustered K coordinates.

Masks stay bit-packed. Current K/V and exact selected membership are unchanged.
Each CTA handles one Q-group and 32 output words (1024 K-token positions).
"""
import triton as tr
import triton.language as tl


@tr.jit
def pack_mask(MASK, ORDER, PACK, N: tl.constexpr, H: tl.constexpr,
              G: tl.constexpr, W: tl.constexpr, H0: tl.constexpr, prefix: tl.constexpr = 512):
    row = tl.program_id(0)
    batch_head = tl.program_id(2)
    head = H0 + batch_head
    slot = tl.program_id(1) * 1024 + tl.arange(0, 1024)
    valid = slot < N - prefix
    token = tl.load(ORDER + head * (N - prefix) + slot, valid, 0)
    source = (head.to(tl.int64) * G + row) * W + token // 32
    word = tl.load(MASK + source, valid, 0)
    selected = ((word >> (token % 32)) & 1) & valid

    # The 32 selected bits become one uint32 word. Invalid suffix bits are zero.
    bits = tl.reshape(selected, (32, 32)).to(tl.uint32) << tl.arange(0, 32)[None, :]
    packed = tl.sum(bits, 1)
    column = tl.program_id(1) * 32 + tl.arange(0, 32)
    destination = (batch_head.to(tl.int64) * G + row) * W + column
    tl.store(PACK + destination, packed, column < W)
