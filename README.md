# limbmm

Fast batched double-precision matrix multiply for NVIDIA GPUs with slow FP64. The multiply itself uses integer math only.

```python
import torch, limbmm
a = torch.randn(1000, 50, 50, dtype=torch.float64, device="cuda")
b = torch.randn(1000, 50, 50, dtype=torch.float64, device="cuda")
c = limbmm.matmul(a, b)
```

## Install

You need Linux, an NVIDIA GPU (Ampere or newer) and the CUDA Toolkit, because `nvcc` compiles the kernel during the install:

```
pip install git+https://github.com/sachinsingh018/limbmm
```

Set `LIMBMM_ARCH=sm_89` to pick a GPU by hand. To run the tests, clone the repo and run `pytest tests`.

Needs an Ampere GPU or newer. Only tested on an L4. Older cards such as the T4 have too little shared memory and give an error.

## Read this first: badly scaled data

Every row of `a` and column of `b` is scaled by its biggest value. Much smaller values in the same row or column lose digits, or vanish:

`[1e20, 1] @ [1e-20, 1]` is 2. Ordinary double precision gives 2. **limbmm gives 0.**

For a shared dimension K up to 256, `alpha = 1`, `beta = 0` and normal numbers, with u = 2^-53:

`error <= (1 + u) * K * u * max|row of a| * max|column of b| + u * |exact result|`

If your rows mix very different units, rescale them first or use ordinary matmul.

## Other limits
- With K above 256, the sum runs in pieces of 256. Each piece is rounded and added with FP64, so big values that cancel between pieces lose digits, and a piece can overflow even if the total would not.
- `alpha` is applied after the product is rounded, so the product itself must fit in a double.
- Subnormal inputs count as 0, and results that small become 0.
- A row or column holding infinity or NaN gives NaN.
- FP64 instructions run only for `alpha` other than 1, `beta` other than 0, or K above 256.
- No gradients. `out` must not overlap the inputs or itself. This is checked.
- If the batch dimensions of an array have gaps, it is copied first, which costs time.

## Status

Early version, tested on one GPU model (NVIDIA L4, CUDA 13.0). All 52 tests pass there, including bit-for-bit comparisons with an exact integer model.

## Speed

The installed package against `torch.bmm` (PyTorch 2.14.1) on an NVIDIA L4, with evenly scaled random matrices. TFLOPS, higher is better. "Large" batches hold about 400 MB in total, "small" ones about 17 MB.

| Size | Large: limbmm | Large: torch.bmm | Lead | Small batch lead |
|---|---|---|---|---|
| 16 | 0.31 | 0.09 | 3.5x | 1.9x |
| 32 | 0.52 | 0.37 | 1.4x | **0.8x to 0.9x (slower)** |
| 48 | 0.55 | 0.23 | 2.4x | 1.7x |
| 50 | 0.45 | 0.19 | 2.3x | 1.9x |
| 64 | 0.70 | 0.40 | 1.7x | 1.3x |
| 96 | 0.60 | 0.30 | 2.0x | 1.7x |
| 100 | 0.49 | 0.22 | 2.2x | 2.1x |
| 128 | 0.75 | 0.41 | 1.8x | 1.7x |
| 200 | 0.56 | 0.28 | 2.0x | 2.2x |
| 256 | 0.86 | 0.41 | 2.1x | 2.1x |

The fixed-size prototype kernels in `prototypes/sizes.cu` are faster than the package at many of these sizes (for example 1.02 at size 64 in large batches), so there is room to improve.

From size 512 up, use [GEMMul8](https://github.com/RIKEN-RCCS/GEMMul8), which was far faster there.

## How it works

1. Find the biggest exponent in each row of `a` and each column of `b`.
2. Turn every value into a 54-bit integer on that scale and split it into two 27-bit pieces.
3. Multiply and add the pieces in three 64-bit totals.
4. Join the totals into one 128-bit integer and round once to a double.

See it in action: [interactive page](https://sachinsingh018.github.io/limbmm/).

## What is in here

- `limbmm/`: the kernel, C API and Python wrapper
- `tests/`: GPU tests that compare results bit for bit with an exact integer model
- `prototypes/`: the earlier kernels and their benchmarks
- `checks/`: simulations that need no GPU

Built with help from an AI assistant (Claude).

## License

MIT, see `LICENSE`.
