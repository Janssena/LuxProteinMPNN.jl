# Benchmark suite: each object's forward vs the reference Julia and/or PyTorch implementation,
# across input sizes. Requires the Python venv at reference/ProteinMPNN/.venv (see test/pysetup.jl).
# Mirrors the src/ tree; run with `julia --project=test test/runbench.jl`.
include(joinpath(@__DIR__, "testsetup.jl"))

println("="^70)
println(" LuxProteinMPNN benchmarks (Julia vs reference Julia / PyTorch)")
println("="^70)

include("utils/nn_ops.bench.jl")
include("features/extraction.bench.jl")
include("layers/primitives.bench.jl")
include("layers/edge_projection.bench.jl")
include("layers/encoder_layer.bench.jl")
include("layers/decoder_layer.bench.jl")
include("models/protein_mpnn.bench.jl")
include("inference.bench.jl")

println("\nDone.")
