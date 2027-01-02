import torch
import triton
import triton.language as tl

@triton.jit
def row_sum_kernel(x_ptr, output_ptr, M, N, stride_xm, BLOCK_SIZE_N: tl.constexpr):
    # TODO
    row = tl.program_id(axis=0)
    start = row * stride_xm

    # my before had offsets = 6,7,8,9 and N equal to 3; leading to all false.
    cols = tl.arange(0, BLOCK_SIZE_N)
    mask = cols < N
    
    offset = start + cols

    x = tl.load(x_ptr + offset, mask=mask, other=0.0) 

    out = tl.sum(x, axis=0) # uses a tree

    tl.store(output_ptr + row, out)

def row_sum(x: torch.Tensor) -> torch.Tensor:
    # TODO
    out = torch.empty((x.shape[0],), device="cuda")
    M, N = x.shape
    grid = (M,)

    # i had block size at 1024. that was without me thinking about lanes
    row_sum_kernel[grid](x, out, M, N, x.stride(0), BLOCK_SIZE_N=triton.next_power_of_2(N))

    return out