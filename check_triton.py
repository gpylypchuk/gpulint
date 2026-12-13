import torch, triton, triton.language as tl

@triton.jit
def add(x, y, out, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    tl.store(out + i, tl.load(x + i, mask=m) + tl.load(y + i, mask=m), mask=m)

n = 1 << 20
x = torch.rand(n, device="cuda"); y = torch.rand(n, device="cuda"); o = torch.empty_like(x)
add[(triton.cdiv(n, 1024),)](x, y, o, n, BLOCK=1024)
print(torch.cuda.get_device_name(), "| Triton", triton.__version__,
      "| OK:", torch.allclose(o, x + y))
