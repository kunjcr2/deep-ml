import torch
import triton
import triton.language as tl

@triton.jit
def relu_kernel(x_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    # TODO
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offset = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offset < n_elements

    x = tl.load(x_ptr + offset, mask=mask)

    output = tl.maximum(x, 0)

    tl.store(output_ptr + offset, output, mask=mask)

def relu(x: torch.Tensor) -> torch.Tensor:
    # TODO
    out = torch.empty_like(x)
    n = out.numel()
    grid = lambda meta: (triton.cdiv(n,meta["BLOCK_SIZE"]),)

    relu_kernel[grid](x, out, n, BLOCK_SIZE=1024)

    return out # forgot this lol
