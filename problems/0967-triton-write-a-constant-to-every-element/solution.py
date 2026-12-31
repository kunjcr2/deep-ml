import torch
import triton
import triton.language as tl

@triton.jit
def fill_kernel(output_ptr, n, value, BLOCK_SIZE: tl.constexpr):
    # TODO: tiled write of `value` to output[0:n]
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offset = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offset < n

    out = tl.full(shape=(BLOCK_SIZE,), value=value, dtype=tl.float32)

    tl.store(output_ptr + offset, out, mask=mask)

def fill(n: int, value: float) -> torch.Tensor:
    # TODO: allocate output, launch fill_kernel, return
    out = torch.empty((n,), device="cuda", dtype=torch.float32) # had to throw my boi to cuda
    
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)

    fill_kernel[grid](out, n, value, BLOCK_SIZE=1024)

    return out
