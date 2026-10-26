# CUDA Backend

Deepity's CPU path (AVX2/AVX-512, OpenBLAS/MKL) is the mature, benchmarked one. The CUDA backend is under active development, targeted at large-scale ImageNet-style training rather than the CPU path's MNIST-scale benchmarks.

## Using it

Pass `device="cuda"` or `device="gpu"` (both accepted) to any network constructor. Default is `"cpu"`.

```python
from deepity import SimplePCN, Linear, Sigmoid

net = SimplePCN(Linear(784, 512), Sigmoid(), Linear(512, 10), batch_size=250, device="cuda")
```

CUDA support is detected automatically at build time (`find_package(CUDAToolkit QUIET)` in `CMakeLists.txt`); if no toolkit is found, the project builds and runs CPU-only with no error. The `DEEPITY_ENABLE_CUDA` CMake option defaults `ON`, so this is opt-out, not opt-in, given a working CUDA install.

## Architecture

`Deep::CUDABackend` (`include/deepity/backend/CUDABackend.h`) implements the same `IComputeBackend` interface the CPU backend does:

- Device kernels for elementwise ops (`src/backend/cuda/CUDABackendElementwise.cu`, `CUDABackendActivations.cu`)
- cuBLAS for GEMM (`CUDABackendGemm.cu`)
- CUTLASS for the fused forward path (`CUDABackendFusedOps.cu`)
- CUDA graph capture/replay for the settling loop (`BeginGraphCapture`/`EndGraphCapture`/`ReplayGraph`), so a multi-step settling loop replays as one captured graph instead of re-dispatching each kernel every step
- TF32 enabled by default for the GEMM and convolution paths

Built for compute capabilities 7.0 through 9.0 by default (`CMAKE_CUDA_ARCHITECTURES "70;75;80;86;90"`, i.e. Volta through Hopper), overridable with `-DCMAKE_CUDA_ARCHITECTURES=<arch>` for a narrower, faster build targeting one GPU generation.

Development and testing happens on the Ohio Supercomputer Center (Project PAS0350), on NVIDIA A100 GPUs.

## Current limitations

- **Convolution is im2col + cuBLAS-GEMM**, not cuDNN. A cuDNN-backed path exists in source (`CUDABackendCudnnConv.cu`), but per its own header comment it currently builds to false-returning stubs that fall back to the existing im2col+GEMM path. TF32 is already on, but im2col+GEMM still trails cuDNN's specialized small-kernel (e.g. 3x3) convolution algorithms. See the main repo's [roadmap](https://github.com/Deepity-HQ/Deepity#architecture--roadmap).
- **Stable large-scale ImageNet training is still being tuned.** `research/imagenet_pc_vgg7_ce.py` is the active training script; see [Examples](Examples) for its CLI.
- **No CUDA numbers are published yet.** The README's benchmark table is CPU-only; there's no CUDA-vs-CPU or CUDA-vs-other-library comparison in the repo yet.
