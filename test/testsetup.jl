# ==============================================================================
# Shared test/benchmark setup.
#
# Loaded once by runtests.jl / runbench.jl; the per-object `*.test.jl` and `*.bench.jl` files
# assume it is present (they also include it via the guard below when run standalone).
#
# Provides: PyCall + a weight-synced PyTorch reference (`torch`, `mpnn_utils`), the Lux package
# internals, conversion helpers, and builders for models/inputs of a given size.
# ==============================================================================

const TEST_SETUP_LOADED = true

include(joinpath(@__DIR__, "pysetup.jl"))          # PyCall + reference/ProteinMPNN on sys.path

using Test
using Lux
using Random
using Statistics
using LinearAlgebra
using LuxProteinMPNN

# Internal (unexported) functions exercised by the object tests.
import LuxProteinMPNN: backbone_atoms_with_cb, pairwise_distances, get_knn_indices, rowwise_cross,
    rbf_encode, positional_buckets, positional_onehot, gather_neighbors, repeat_node_features,
    mask_attend_from_mask, get_mask_attend, get_positional_features, coordinate_rbf_features,
    protein_mpnn_features, EdgeProjection, EncoderLayer, DecoderLayer, PositionWiseFF, MessageMLP,
    _causal_mask, _order_rank, update_state

const torch = pyimport("torch")
const F = pyimport("torch.nn.functional")
const mpnn_utils = pyimport("protein_mpnn_utils")
const np = pyimport("numpy")

# Standalone Python references for primitive-parity tests.
py"""
import torch

def compute_cb_atoms(X):
    X_N, X_CA, X_C, X_O = X[:,:,0,:], X[:,:,1,:], X[:,:,2,:], X[:,:,3,:]
    b = X_CA - X_N; c = X_C - X_CA
    a = torch.cross(b, c, dim=-1)
    X_CB = -0.58273431 * a + 0.56802827 * b - 0.54067466 * c + X_CA
    return {'N': X_N, 'CA': X_CA, 'C': X_C, 'O': X_O, 'CB': X_CB}

def rbf_encode_standalone(D, num_rbf=16, D_min=2.0, D_max=22.0, D_count=16):
    mu = torch.linspace(D_min, D_max, num_rbf).to(D.device)
    sigma = (D_max - D_min) / D_count
    return torch.exp(-((D.unsqueeze(-1) - mu) / sigma) ** 2)

def py_positional_buckets(offset, chain_mask):
    B, N, K = offset.shape
    buckets = torch.zeros_like(offset, dtype=torch.int64); mrf = 32
    for b in range(B):
        for n in range(N):
            for k in range(K):
                if chain_mask[b, n, k] == 0:
                    buckets[b, n, k] = 65
                else:
                    buckets[b, n, k] = max(0, min(2 * mrf, int(offset[b, n, k]) + mrf))
    return buckets
"""

include(joinpath(@__DIR__, "python_helpers.jl"))   # to_py, sync_* (Julia -> PyTorch)
include(joinpath(@__DIR__, "testutils.jl"))        # ref-Julia sync + (C,N,B) <-> ref conversions

# Reference pure-Julia implementation 
# e.g. EdgeProjection / feed-forward, and by the benchmarks).
include(joinpath(@__DIR__, "..", "reference", "ProteinMPNN.jl", "src", "ProteinMPNN.jl"))
import .ProteinMPNN as RefMPNN

# --- builders ---------------------------------------------------------------------------------

"""
    synced_models(; C=128, num_layers=3, K=30, seed=42)

Build a Lux `ProteinMPNN` and a PyTorch `ProteinMPNN` with identical (synced) weights.
Returns `(; model, ps, st, py, rng)`.
"""
function synced_models(; C=128, num_layers=3, K=30, seed=42, ca_only=false)
    rng = Random.default_rng(); Random.seed!(rng, seed)
    # Qualify: including the reference `module ProteinMPNN` (as Ref) shadows the exported type name.
    model = LuxProteinMPNN.ProteinMPNN(C, C; num_encoder_layers=num_layers, num_decoder_layers=num_layers, k_neighbors=K, ca_only=ca_only)
    ps, st = Lux.setup(rng, model)
    py = mpnn_utils.ProteinMPNN(; num_letters=21, node_features=C, edge_features=C, hidden_dim=C,
        num_encoder_layers=num_layers, num_decoder_layers=num_layers, k_neighbors=K, augment_eps=0.0f0, ca_only=ca_only)
    py.eval()
    sync_model!(py, ps)   # Julia -> PyTorch (python_helpers.jl)
    return (; model, ps, st, py, rng)
end

"""
    make_input(N, B; K=30, seed=1)

Random backbone of length `N`, batch `B`, as a `ProteinMPNNInput` plus the matching PyTorch
tensors (transposed to torch's (B, N, ...) layout). Returns a NamedTuple.
"""
function make_input(N, B; K=30, seed=1)
    rng = Random.default_rng(); Random.seed!(rng, seed)
    X = randn(rng, Float32, 3, 4, N, B)
    mask = trues(N, B)
    residue_idx = stack([collect(1:N) for _ in 1:B], dims=2)
    chain_idx = ones(Int, N, B)
    seq = rand(rng, 1:21, N, B)
    input = ProteinMPNNInput(X, mask, residue_idx, chain_idx, seq)
    return (; input, X, mask, residue_idx, chain_idx, seq,
            X_py = to_py(permutedims(X, (4, 3, 2, 1))),
            mask_py = to_py(Float32.(mask')),
            residue_idx_py = to_py(collect(residue_idx')),
            chain_idx_py = to_py(collect(chain_idx')),
            S_py = to_py(collect((seq .- 1)')),
            rng)
end

# Compare a Lux node array (C, N, B) / edge array (C, K, N, B) to a PyTorch tensor in torch layout.
py_nodes(t) = permutedims(t.detach().numpy(), (3, 2, 1))   # (B,N,C) -> (C,N,B)
py_edges(t) = permutedims(t.detach().numpy(), (4, 3, 2, 1)) # (B,N,K,C) -> (C,K,N,B)

# --- benchmarking helpers (used by *.bench.jl) ------------------------------------------------
using BenchmarkTools

# Time budget / sample cap for every `bench_ms` measurement. A budget (not a fixed 20-sample count)
# means fast ops get thousands of samples for a stable estimate, while slow ops still finish
# promptly. `evals=1` keeps each sample equal to exactly one call (representative for these
# allocating, functional closures; no cross-eval cache reuse).
const BENCH_SECONDS = 2.0
const BENCH_SAMPLES = 100_000

"""
    bench_ms(f) -> (; min, median, alloc)

Benchmark the no-arg closure `f` (warmed up first). Returns the **minimum** and **median** sample
times (ms) and the per-call allocation (`alloc`, bytes).

`min` is the standard statistic for deterministic CPU kernels — the run least perturbed by GC
pauses, OS scheduling, and (in this process) PyTorch thread contention, so it's the reproducible
head-to-head number. `median` includes that noise (GC especially), so a large min↔median gap flags
an allocation/GC-bound op. `alloc` is meaningful only for Julia closures (it can't see inside a
PyCall/torch call). Uses a time budget (`BENCH_SECONDS`) capped at `BENCH_SAMPLES`, `evals=1`.
"""
function bench_ms(f)
    f()          # force compilation before measuring
    GC.gc()      # start each measurement from a clean heap so GC timing doesn't drift between calls
    t = @benchmark $f() samples = BENCH_SAMPLES seconds = BENCH_SECONDS evals = 1 gctrial = true
    return (min = round(minimum(t).time / 1e6; digits=3),
            median = round(median(t).time / 1e6; digits=3),
            alloc = t.memory)
end

# Human-readable allocation size.
_fmt_alloc(bytes::Integer) =
    bytes ≥ 1024^2 ? "$(round(bytes / 1024^2; digits=1)) MB" :
    bytes ≥ 1024   ? "$(round(bytes / 1024; digits=1)) KiB" : "$(bytes) B"

"""
Print one comparison row as `min / median ms`. The Julia column also shows per-call allocation
(competitors omit it — allocation can't be measured inside a PyCall/torch call). Example:
`EdgeProjection   Julia 2.81 / 3.03 ms (12.2 MB)  |  PyTorch 1.77 / 1.83 ms`
"""
function bench_row(label, jl; competitors...)
    j = bench_ms(jl)
    parts = ["Julia $(j.min) / $(j.median) ms ($(_fmt_alloc(j.alloc)))"]
    for (name, f) in competitors
        c = bench_ms(f)
        push!(parts, "$(name) $(c.min) / $(c.median) ms")
    end
    println(rpad(label, 34), join(parts, "  |  "))
end
