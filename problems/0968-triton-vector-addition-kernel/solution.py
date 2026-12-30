import torch
import triton
import triton.language as tl

@triton.jit
def add_kernel(x_ptr, y_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    # TODO: standard tiling preamble, then load/add/store with mask

    pid = tl.program_id(axis=0) # gets the program ID for current program - GPU gives this
    # axis = 0 says that the program has data in 1D, so give me pid that way

    block_start = pid * BLOCK_SIZE # These are the start of the blocks. Since everything runs in blocks, we need the start pointers of the blocks

    offset = block_start + tl.arange(0, BLOCK_SIZE) # this gives offsets of all the things that are going to run from this program. in our case 0 to block size numbers. ASK GPT if you dont get it lol.

    mask = offset < n_elements # if we dont have enough elements to fill up the whole pragram block size thing, we add a mask of [TRUE, TRUE, FALSE, ..., FALSE] <-- we are not allowed to touch

    # now we load the elements from the pointer location of a + the offset for this program particularly. we load b as well 
    # These are loaded to registers from HBM
    # we also respect the mask here that, if something is false, dont even load it, save compute and correctness
    # Also this is fast since these elements are contagious to each other and this tl.load brings a segment of chunks instead of just one byte or something.
    x = tl.load(x_ptr + offset, mask=mask)
    y = tl.load(y_ptr + offset, mask=mask)

    c = x + y # actual maths, since they both are single blocks, it happens element wise.

    tl.store(output_ptr + offset, c, mask=mask) # the same way we store it to the c_ptr + offset location, and mask helps with the dirty writes too

def add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    # TODO: allocate output, compute grid, launch kernel, return output

    # a kernal doesnt run by itself. it needs a wrapper that can launch the kernal
    c = torch.empty_like(x) # making an empty output tensor. GPU assumes this is on GPU. It has the same size as a, so using empty_like. Also they are NOT zeros. it would really matter since we are going to over write it anyways.

    n = c.numel() # getting number of n_elements. numel is just num_elements

    grid = lambda meta: (triton.cdiv(n, meta['BLOCK_SIZE']),)
    # wtf is this. This is to answer how many progrms we need. torch.cdiv(x, y), is nothing fancy but just a ceiling division of x/y. 10/4, normally is 2.5, fdiv is 2 and cdiv is 3. we need cdiv since if we used fdiv, then last few elements will not be considered leading to issues.
    # also this is a using meta which is a metadata of triton kernal library which keeps a key-value pairs of different things inluding warps and block size and a bunch more.
    # one final thing, we use a single number tuple, since we have a single dim vector which requires grids in 1D, if we had more dimensions, we would use more dimensional grids, since our n wont be just n, but it could be row, col or batch, row, col and so open

    add_kernel[grid](x, y, c, n, BLOCK_SIZE=1024)
    # we launch the kernal. kernal name followed by [grid], this launches (num_programs, ) programs. we pass in a b c n block size as usual since based on which program it is, we are going to work inside the kernal itself about it

    return c