# Correctness suite: type-stability, behaviour across settings, and parity vs the PyTorch (or, where
# the feature pipelines differ, the reference Julia) implementation. Requires the Python venv at
# reference/ProteinMPNN/.venv (see test/pysetup.jl). Each file mirrors an object under src/.
using Test, AppleAccelerate

include(joinpath(@__DIR__, "testsetup.jl"))

@testset "LuxProteinMPNN" begin
    include("utils/nn_ops.test.jl")
    include("features/extraction.test.jl")
    include("layers/primitives.test.jl")
    include("layers/edge_projection.test.jl")
    include("layers/encoder_layer.test.jl")
    include("layers/decoder_layer.test.jl")
    include("models/protein_mpnn.test.jl")
    include("inference.test.jl")
end
