# LuxProteinMPNN.jl

A high-performance, pure Julia port of the **ProteinMPNN** deep learning architecture for robust protein sequence design, built on top of the modern and modular **[Lux.jl](https://github.com/LuxDL/Lux.jl)** framework.

Developed to provide seamless integration with Julia's automatic differentiation and compiling ecosystems.

---

## Key Features

- **Verified Numerical Parity**: The test suite checks every operation — feature extraction, edge projection, message-passing layers, full scoring, and sampling — against **both** the original **PyTorch** implementation and the reference Julia implementation ([`ProteinMPNN.jl`](https://github.com/Janssena/ProteinMPNN.jl)). Sampling is bit-identical to the reference under fixed randomness.
- **Autoregressive Decoding Optimization**: A highly-optimized $O(N)$ sampling loop with a static causal mask that avoids redundant forward computation across decoding steps. Sampling is faster than both the PyTorch and reference Julia implementations (see [Benchmarking](#benchmarking)).
- **Explicit Parameter Architecture**: Built on Lux's functional paradigm — parameters `ps` and state `st` are kept isolated for seamless multi-device distribution, fine-tuning, and metadata tracking. A whole `ProteinMPNNInput` moves to a device in one call (`gpu_device()(input)`).
- **Pre-trained Weights**: Lazily fetches and caches the canonical vanilla / soluble / CA-only checkpoints from the Hugging Face Hub.

---

## Installation

To install the package, open the Julia REPL, enter the package manager mode by pressing `]`, and run:

```julia
pkg> add https://github.com/Janssena/LuxProteinMPNN.jl.git
```

The package will soon be added to the General Julia registry.

---

## Quick Start Guide

### 1. Define the Model Inputs

Batch inputs are loaded via the `ProteinMPNNInput` container. Coordinate tensors expect the standard dimensions $(3, \text{Atoms}=4, \text{Residues}=N, \text{Batch}=B)$, where the four atoms are the backbone $[N, C\alpha, C, O]$.

```julia
using LuxProteinMPNN
using Random

N, B = 100, 1  # 100 residues, batch size 1

X = randn(Float32, 3, 4, N, B)         # backbone coords: N, CA, C, O
mask = trues(N, B)                     # Bool: true = present, false = padding
residue_idx = repeat(1:N, 1, B)        # sequential residue indices
chain_idx = ones(Int, N, B)            # chain identifier for multi-chain context

# The 5th argument is the sequence (Int codes 1–21); pass `nothing` to sample de novo.
input = ProteinMPNNInput(X, mask, residue_idx, chain_idx, nothing)
```

### 2. Setup and Sample Sequences

Instantiate the `ProteinMPNN` model, initialize the parameters, and run the autoregressive sampler:

```julia
using Lux

# Standard dimensions: 128-node, 128-edge embeddings
model = ProteinMPNN(128, 128; num_encoder_layers=3, num_decoder_layers=3)

rng = Random.default_rng()
ps, st = Lux.setup(rng, model)

# Perform optimized O(N) sampling
sampled_indices, st_new = sample(model, ps, st, input; temperature=0.1f0)
```

`sample` also accepts `omit_AA_mask`, `bias_by_res`, and `chain_mask` keywords for constrained
design, and `tied_sample` decodes tied positions (e.g. homo-oligomers) jointly. The returned
`st_new` is the completed state (kNN graph, decoding order, Gumbel noise) — reuse it across calls
on the same backbone to skip re-preparation.

### 3. Score or Extract Probabilities

Given a backbone (and, where required, a sequence of Int codes 1–21), obtain per-position
amino-acid distributions. The `*_logits` functions return raw `(21, N, B)` **logits**; the matching
`*_probs` functions return the **softmax** of those logits (normalised probabilities):

```julia
seq = rand(1:21, N, B)
scored_input = ProteinMPNNInput(X, mask, residue_idx, chain_idx, seq)

# Logits (21, N, B)
logits,   _ = score(model, ps, st, scored_input)                # conditional (teacher-forced)
c_logits, _ = conditional_logits(model, ps, st, scored_input)   # conditional, along a decoding order
u_logits, _ = unconditional_logits(model, ps, st, input)        # single pass, no sequence context

# Probabilities (softmax over the amino-acid axis)
c_probs, _ = conditional_probs(model, ps, st, scored_input)
u_probs, _ = unconditional_probs(model, ps, st, input)
probs = Lux.softmax(logits; dims=1)                             # e.g. for score's logits
```

### 4. Load Pre-trained Weights

The official ProteinMPNN weights are shipped as a lazy [Julia Artifact](https://pkgdocs.julialang.org/v1/artifacts/):
the first call downloads and caches the bundle in your Julia depot, subsequent calls are offline, and
there is **no Python dependency at runtime**.

```julia
# Lazily fetch and cache canonical 48-neighbor vanilla weights!
model, ps, st = ProteinMPNN(:vanilla_48_020)

# Sample using production-ready parameters
sampled_indices, _ = sample(model, ps, st, input; temperature=0.1f0)
```

Available factory presets:
- **Vanilla**: `:vanilla_48_002`, `:vanilla_48_010`, `:vanilla_48_020`, `:vanilla_48_030`
- **Soluble**: `:soluble_48_002`, `:soluble_48_010`, `:soluble_48_020`, `:soluble_48_030`
- **CA-only**: `:ca_48_002`, `:ca_48_010`, `:ca_48_020`, `:ca_48_030`

The preset fully determines the architecture. **CA-only** presets use a distinct Cα-only feature
pipeline (nine Cα-triplet RBFs plus coarse backbone-orientation features) and read only the Cα atom
(index 2 of the `(N, Cα, C, O)` coordinate tensor) — the other backbone atoms may be left arbitrary.
You can also construct an untrained CA-only model directly with `ProteinMPNN(128, 128; ca_only=true)`.

---

## Benchmarking

Every operation is benchmarked against **both** the reference Julia implementation
([`ProteinMPNN.jl`](https://github.com/Janssena/ProteinMPNN.jl)) and the original **PyTorch**
implementation (CPU), from identical (weight-synced) models and inputs.

Each cell reports **`min / median`** wall-time in milliseconds. `min` is the reproducible
head-to-head number (least perturbed by GC, OS scheduling, and in-process thread contention);
`median` includes that noise, so a wide `min`↔`median` gap indicates an allocation/GC-bound op.
The **allocation** column is the per-call heap traffic of the Julia implementation (it cannot be
measured inside a PyTorch/PyCall call, so the reference columns omit it).

Configuration: `C = 128`, `K = 30`, 3 encoder + 3 decoder layers, batch `B = 1`, random weights and
backbones. Measured on Apple Silicon (macOS, arm64), Julia 1.12, with Julia and PyTorch both on CPU.
Absolute numbers are hardware-dependent; elementwise ops reproduce to ~0.3% and matmul-bound ops to
~7% (laptop thermal floor).

### N = 100 residues

| Operation | LuxProteinMPNN.jl (min / median) | alloc | ProteinMPNN.jl | PyTorch (CPU) |
| :--- | ---: | ---: | ---: | ---: |
| `gather_neighbors` | 0.149 / 0.225 | 1.5 MB | 0.315 / 0.397 | 0.146 / 0.348 |
| `get_knn_indices` | 0.066 / 0.070 | 117 KiB | 0.081 / 0.089 | 0.168 / 0.197 |
| `rbf_encode` | 0.186 / 0.197 | 192 KiB | 0.141 / 0.149 | 0.146 / 0.221 |
| Feature extraction (full) | 5.39 / 5.54 | 4.7 MB | 5.67 / 6.17 | 11.91 / 15.89 |
| `coordinate_rbf_features` | 5.29 / 5.71 | 4.6 MB | — | — |
| PositionWiseFF | 0.291 / 0.361 | 288 KiB | 0.717 / 0.826 | 0.141 / 0.225 |
| EdgeProjection | 1.269 / 1.549 | 6.1 MB | 2.202 / 2.614 | 0.800 / 1.301 |
| Encoder stack (3 layers) | 39.21 / 48.13 | 73.3 MB | 65.98 / 75.44 | 16.12 / 20.28 |
| Decoder stack (3 layers) | 15.29 / 19.07 | 33.6 MB | 52.70 / 58.09 | 8.57 / 15.34 |
| **Score (full forward)** | **59.29 / 63.34** | 120.2 MB | 135.74 / 151.79 | 38.46 / 45.41 |
| **Sample (autoregressive)** | **101.45 / 111.64** | 149.3 MB | 139.56 / 146.23 | 148.69 / 166.80 |

### N = 200 residues

| Operation | LuxProteinMPNN.jl (min / median) | alloc | ProteinMPNN.jl | PyTorch (CPU) |
| :--- | ---: | ---: | ---: | ---: |
| `gather_neighbors` | 0.304 / 0.418 | 3.0 MB | 0.830 / 0.872 | 0.328 / 0.662 |
| `get_knn_indices` | 0.257 / 0.269 | 395 KiB | 0.310 / 0.329 | 0.351 / 0.404 |
| `rbf_encode` | 0.373 / 0.403 | 384 KiB | 0.283 / 0.311 | 0.167 / 0.259 |
| Feature extraction (full) | 10.92 / 11.59 | 9.6 MB | 12.19 / 13.89 | 27.34 / 32.11 |
| `coordinate_rbf_features` | 10.56 / 11.59 | 9.2 MB | — | — |
| PositionWiseFF | 0.478 / 0.612 | 544 KiB | 1.384 / 1.551 | 0.203 / 0.298 |
| EdgeProjection | 2.641 / 3.076 | 12.2 MB | 4.809 / 5.241 | 1.441 / 2.267 |
| Encoder stack (3 layers) | 71.26 / 81.66 | 148.6 MB | 131.38 / 138.40 | 21.21 / 31.22 |
| Decoder stack (3 layers) | 31.67 / 34.39 | 67.0 MB | 102.81 / 114.37 | 15.41 / 26.38 |
| **Score (full forward)** | **122.59 / 133.22** | 242.3 MB | 282.06 / 426.00 | 68.37 / 80.18 |
| **Sample (autoregressive)** | **187.31 / 193.31** | 300.7 MB | 259.22 / 273.77 | 300.14 / 358.25 |

**Highlights** (min, N = 200): the full **score** forward is **~2.3× faster** than the reference
Julia implementation (and ~1.8× the PyTorch CPU time), and **autoregressive sampling is faster than
both** the reference Julia (~1.4×) and PyTorch CPU (~1.6×) thanks to the $O(N)$ decoding loop. The
remaining gap to PyTorch on the encoder/decoder stacks is single-threaded elementwise work
(GELU / LayerNorm) versus PyTorch's multithreading — best closed on GPU.

To reproduce the full suite locally (requires the Python reference environment):

```bash
julia --project=test test/runbench.jl
```

---

## Verification

The test suite checks every operation — feature extraction, edge projection, RBF encoding,
message-passing layers, full scoring, and sampling — for numerical parity against the PyTorch
original and the reference Julia implementation, and asserts type stability of each layer forward.
Tests and benchmarks mirror the `src/` tree (`test/<path>.test.jl` / `.bench.jl`).

```bash
julia --project=test test/runtests.jl
```

> **Note:** the test and benchmark suites build a weight-synced PyTorch model through PyCall, so
> they require the reference Python environment (`reference/ProteinMPNN`) to be available.

---

## Parity with the original ProteinMPNN

The scripts in [`scripts/`](scripts/) load real structures through the original PyTorch data
pipeline (`parse_PDB` + `tied_featurize`), transport them into a Julia `ProteinMPNNInput`, and run
**both** implementations from the same checkpoint.

**Predicted distributions are numerically identical.** Over **100 structures downloaded from the
PDB** (19,072 residues) the conditional per-residue log-probabilities `log P(aa | context, backbone)`
agree to a Pearson **r = 0.99999** (max\|Δ\| = 0.16, float32 accumulation over long decode paths),
with **99.65%** mean top-1 agreement — every structure exceeds 98%.

![log-probability parity](figures/parity_logprobs.png)

```bash
# downloads ~100 PDBs from RCSB (cached), then compares both implementations
julia --project=scripts scripts/compare_parity.jl 100
```

**Sequence design matches.** Driving both samplers with an identical decoding order and shared
Gumbel noise (`argmax(logits/T + g)`) at `T = 0.1`, the Julia and PyTorch designs are ~80–85%
identical; the remaining differences are single floating-point argmax flips that cascade through
autoregressive decoding (they are *not* model divergence — see the distribution parity above). The
backbone is rendered with [`ProtPlot.jl`](https://github.com/MurrellGroup/ProtPlot.jl).

![sampling comparison, 6MRR](figures/sample_6MRR.png)

```bash
julia --project=scripts scripts/compare_sampling.jl
```

---

## Reference
- Reference implementation: [ProteinMPNN.jl](https://github.com/Janssena/ProteinMPNN.jl)
- Original ProteinMPNN implementation: [dauparas/ProteinMPNN](https://github.com/dauparas/ProteinMPNN)
- Publication: Dauparas, J., et al. *"Robust deep learning–based protein sequence design using ProteinMPNN."* Science (2022).

## License

`LuxProteinMPNN.jl` is released under the [MIT License](LICENSE).
