# LuxProteinMPNN.jl

[![Build Status](https://github.com/Janssena/LuxProteinMPNN.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/Janssena/LuxProteinMPNN.jl/actions/workflows/CI.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A high-performance, pure Julia port of the **ProteinMPNN** deep learning architecture for robust protein sequence design, built on top of the modern and modular **[Lux.jl](https://github.com/LuxDL/Lux.jl)** framework.

Developed to provide seamless integration with Julia's automatic differentiation and compiling ecosystems, `LuxProteinMPNN.jl` fully supports **[Reactant.jl](https://github.com/EnzymeAD/Reactant.jl)** for high-performance, JIT-compiled XLA model inference.

---

## Key Features

- **Autoregressive Decoding Optimization**: Implements a highly-optimized $O(N)$ sampling loop that avoids redundant forward computations across decoding steps.
- **Reactant.jl Support**: Fully compatible with Reactant's compilation tracer. Provides a `reactant_sample` entry point for Compiled-to-Machine-Code XLA execution pipelines.
- **Verified Numerical Parity**: Formal unit tests verify output parity against the reference implementation to a tolerance of $10^{-6}$.
- **Explicit Parameter Architecture**: Utilizes Lux's functional paradigms, keeping parameters `ps` and state `st` isolated for seamless multi-device distribution, fine-tuning, and metadata tracking.

---

## Installation

To install the package, open the Julia REPL, enter the package manager mode by pressing `]`, and run:

```julia
pkg> add https://github.com/Janssena/LuxProteinMPNN.jl.git
```

---

## Quick Start Guide

### 1. Define the Model Inputs

Batch inputs are loaded via the `ProteinMPNNInput` container. Coordinate tensors expect the standard dimensions $(3, \text{Atoms}=4, \text{Residues}=N, \text{Batch}=B)$, containing $[N, C\alpha, C, O]$ coordinates.

```julia
using LuxProteinMPNN
using Random

N, B = 100, 1  # 100 residues, Batch size 1

X = randn(Float32, 3, 4, N, B)         # 3D coordinates for N, CA, C, O
mask = ones(Float32, N, B)             # Non-missing residue indicators
residue_idx = reshape(1:N, N, B)       # Sequential indices
chain_idx = ones(Int, N, B)            # Chain identifier for multi-chain context

input = ProteinMPNNInput(X, mask, residue_idx, chain_idx, nothing)
```

### 2. Setup and Sample Sequences

Instantiate the `ProteinMPNN` layer, initialize the parameters, and run the autoregressive sampler:

```julia
using Lux

# Standard dimensions: 128-node, 128-edge embeddings
model = ProteinMPNN(128, 128; num_encoder_layers=3, num_decoder_layers=3)

rng = Random.default_rng()
ps, st = Lux.setup(rng, model)

# Perform optimized O(N) sampling
sampled_indices, st_new = sample(model, ps, st, input; temperature=0.1f0)
```

### 3. JIT Inference with Reactant

For high-throughput workloads, compile the sampling pipeline to an optimized XLA binary dynamically via Reactant:

```julia
# Compiles the kernel and executes sampling via Reactant/XLA
compiled_indices, st_compiled = reactant_sample(model, ps, st, input; temperature=0.1f0)
```

---

## Benchmarking

`LuxProteinMPNN.jl` achieves substantial performance improvements over the original dynamic graph representations through optimized spatial gathers and cached state updates.

| Operation | Reference (O(N²)) | Lux (O(N)) Optimized | Speedup |
| :--- | :--- | :--- | :--- |
| **Feature Extraction** | ~1.08s | ~0.013s | **~83x** |
| **Encoder Stack** | ~0.663s | ~0.113s | **~5.8x** |
| **Autoregressive Sampling** | ~1.268s | ~0.202s | **~6.2x** |

To run the benchmarking suite in your local environment:

```bash
julia --project scripts/benchmark.jl
```

---

## Verification

Run the test suite to verify correctness of the internal operations (Edge projections, RBF encodings, and Message Passing Layers) against reference arrays:

```bash
julia --project test/runtests.jl
```

---

## Reference
- Original ProteinMPNN implementation: [dauparas/ProteinMPNN](https://github.com/dauparas/ProteinMPNN)
- Publication: Dauparas, J., et al. *"Robust deep learning–based protein sequence design using ProteinMPNN."* Science (2022).

## License

`LuxProteinMPNN.jl` is released under the [MIT License](LICENSE).
