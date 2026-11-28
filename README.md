# Optimized CUDA Kernels for ASR

Handwritten CUDA C++ kernels for accelerating automatic speech recognition (ASR) inference with [GLM-ASR-Nano](https://huggingface.co/zai-org/GLM-ASR-Nano-2512), a speech recognition model with approximately 2.3 billion parameters.

This project explores GPU memory access patterns, shared-memory tiling, warp-level parallelism and data reuse in transformer inference. Custom CUDA kernels are integrated into a Python inference pipeline, with CPU reference tests and a PyTorch backend for correctness and performance comparisons.

**Status:** Active development. The attention kernel is being refined. Full end-to-end validation and reproducible performance results for this repository version are pending.

## CUDA kernels

| Operation | Source | Optimization focus |
| --- | --- | --- |
| Rotary positional embeddings (RoPE) | `csrc/task1_rope.cu` | Parallel rotation of query and key vectors; efficient global-memory access |
| Reductions, RMSNorm and softmax | `csrc/task2_reduce.cu`, `csrc/task2_reduce.cuh` | Warp shuffles, block-level reductions and one-pass softmax |
| General matrix multiplication (GEMM) | `csrc/task3_gemm.cu` | Shared-memory tiling, with bias and GELU support for linear layers |
| Attention | `csrc/task4_attention.cu` | Streaming key and value tiles through shared memory with online softmax (in development) |

The kernels aim to reduce repeated global-memory accesses by reusing data in shared memory and registers. PyTorch manages GPU tensors and provides reference implementations for comparison.

## Architecture

```mermaid
flowchart TD
    A[Input audio] --> B[ASR inference runner]
    W[Hugging Face model weights] --> C[GLM-ASR-Nano model]
    B --> C
    C --> D[Operation dispatch: ops.py]
    D --> E[Custom CUDA kernels]
    D --> F[PyTorch reference operations]
    E --> G[Operation outputs]
    F --> G
    G --> H[Generated transcription]
```

The model execution logic is defined in `glm_asr_cuda/model.py`. The operation dispatch layer in `glm_asr_cuda/ops.py` selects between the CUDA and PyTorch implementations.

The CUDA source is compiled into a shared library (`libasr_kernels.so`). Python uses `ctypes` to call its C-compatible launch functions, passing GPU memory addresses from PyTorch tensors directly to the kernels.

Individual groups of custom kernels can be enabled independently to evaluate their effects on the actual inference pipeline. Both backends use the same pretrained model weights.

For a more detailed explanation of the model, see [Model architecture](model-tour.md).

## Requirements

- Linux machine with a compatible NVIDIA GPU and driver.
- CUDA Toolkit with `nvcc` available on the PATH (CUDA 12.8 was the original development target).
- C++ build tools and `make`.
- Conda (Miniconda or Anaconda) and internet access for initial setup.
- Approximately 9 GB of available GPU memory, 16 GB of host RAM and 20 GB of disk space, based on the original setup.

The original environment supported RTX 2080 Ti (SM 7.5), RTX A6000 (SM 8.6) and H200 (SM 9.0). Other configurations have not yet been verified for this repository version.

## Getting started

### 1. Clone the repository

```bash
git clone https://github.com/ta10g22/Optimized-CUDA-kernels-for-ASR.git
cd Optimized-CUDA-kernels-for-ASR
```

### 2. Install dependencies and download the model

```bash
bash setup_env.sh
conda activate mls-asr
```

The setup script creates a Conda environment with Python 3.11, installs PyTorch 2.10.0 (CUDA 12.8 wheels), Transformers 5.0.0 and the remaining Python dependencies, and downloads the pretrained `zai-org/GLM-ASR-Nano-2512` model from Hugging Face.

The model weights (approximately 4.5 GB) are cached locally by Hugging Face and are not included in this repository. PyTorch's CUDA wheels do not replace the CUDA Toolkit required to compile the custom kernels.

If using a cluster whose GPU nodes have no internet access, run the download from a node with internet access and a shared home or cache directory.

### 3. Build the CUDA library and tests

```bash
nvidia-smi -L
nvcc --version
make
```

Run the build on a machine or allocated compute node with a compatible NVIDIA GPU. The Makefile generates architecture-specific build directories, such as `build/sm_90/` for an H200.

### 4. Run the PyTorch reference

```bash
bash run.sh --cuda none
```

This runs speech recognition using PyTorch without building the custom CUDA library. The bundled example audio has the following expected transcription:

```text
Concord returned to its place amidst the tents.
```

### 5. Run custom CUDA inference

Enable individual kernel groups or combinations of groups:

```bash
bash run.sh --cuda task1
bash run.sh --cuda task1,task2
bash run.sh --cuda task1,task2,task3
```

After all four kernel tests pass, run the full custom backend:

```bash
bash run.sh --profile
```

The current documented workflow uses the bundled test recording. A convenient interface for arbitrary audio files is planned.

## Correctness and benchmarking

### Kernel-level tests

```bash
make test1  # RoPE
make test2  # Reductions, RMSNorm and softmax
make test3  # Tiled GEMM
make test4  # Attention
make test   # All kernel tests
```

The test programs compare CUDA outputs against CPU reference implementations on model-relevant input shapes and report execution times and performance metrics.

### End-to-end inference

```bash
bash run.sh --cuda none --profile  # PyTorch reference
bash run.sh --profile              # Custom backend, after validation
```

The inference benchmark reports transcription latency, peak GPU memory and transcription correctness. Operation-level profiling reports call counts, GPU time and the share of measured operation time for each operation.

For fair comparisons, use the same GPU (including the same MIG configuration, if applicable), audio input and software environment. Kernel speedups and end-to-end inference speedups should be evaluated separately.

Measured performance results for this repository version will be added after validation.

## Debugging

Synchronize kernel execution to help locate asynchronous CUDA errors:

```bash
ASR_DEBUG=1 bash run.sh
```

Check for invalid memory accesses and shared-memory races with NVIDIA Compute Sanitizer:

```bash
compute-sanitizer build/sm_90/test_task3_gemm small
compute-sanitizer --tool racecheck build/sm_90/test_task3_gemm small
```

Replace `sm_90` with the architecture directory generated for your GPU.

## Repository structure

```text
.
├── csrc/                     # CUDA kernels and C-compatible interfaces
│   ├── asr_kernels.h
│   ├── common.cuh
│   ├── provided.cu
│   ├── task1_rope.cu
│   ├── task2_reduce.cu
│   ├── task2_reduce.cuh
│   ├── task3_gemm.cu
│   └── task4_attention.cu
├── glm_asr_cuda/             # Model execution and operation dispatch
│   ├── __init__.py
│   ├── model.py
│   └── ops.py
├── tests/                    # Correctness and kernel performance tests
├── benchmark.py              # End-to-end inference benchmark
├── Makefile                  # CUDA build configuration
├── model-tour.md             # Model architecture documentation
├── setup_env.sh              # Dependency installation and model download
├── run.sh                    # Build and inference runner
├── test_audio.wav            # Example recording
├── test_audio.txt            # Reference transcription
└── README.md
```

Compiled binaries, Python caches and downloaded model weights are generated locally and should not be committed.

## Further development

- Complete and validate the attention kernel.
- Profile the custom kernels and investigate memory and compute bottlenecks.
- Publish reproducible kernel-level and end-to-end benchmarks.
- Add a convenient interface for user-supplied audio.
- Validate installation on additional CUDA environments.

## Acknowledgements

This project originated as collaborative coursework for Machine Learning Systems at the University of Edinburgh and is being developed further as a GPU inference and kernel optimization project.

The [original course framework](https://github.com/ed-aisys/edin-mls-26-autumn) provides the Python model integration, supporting CUDA kernels, build infrastructure, tests and example assets. The custom kernel implementations include contributions from both coursework collaborators. GLM-ASR-Nano and its pretrained weights are provided by [Z.ai](https://huggingface.co/zai-org/GLM-ASR-Nano-2512).

The upstream code, model and example assets remain subject to their respective licences and redistribution permissions.
