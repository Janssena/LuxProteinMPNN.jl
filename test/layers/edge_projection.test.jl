# Tests for src/layers/edge_projection.jl. Parity is vs the reference Julia impl (the PyTorch
# model uses a different, non-comparable edge-feature pipeline).
if !@isdefined(TEST_SETUP_LOADED)
    let d = @__DIR__
        while !isfile(joinpath(d, "testsetup.jl")) && d != dirname(d); d = dirname(d); end
        include(joinpath(d, "testsetup.jl"))
    end
end

@testset "EdgeProjection" begin
    K, N, B = 8, 10, 1
    pos_dim, rbf_dim, out_dim = 66, 400, 128
    rng = Random.default_rng(); Random.seed!(rng, 42)
    layer = EdgeProjection(pos_dim, rbf_dim, out_dim)
    ps, st = Lux.setup(rng, layer)

    ref = RefMPNN.EdgeProjectionParams(randn(Float32, pos_dim, 16), randn(Float32, 16),
                                   randn(Float32, 16 + rbf_dim, out_dim),
                                   randn(Float32, out_dim), randn(Float32, out_dim))
    sync_edge_proj!(ref, ps)

    pos = rand(rng, Float32, pos_dim, K, N, B)
    rbf = rand(rng, Float32, rbf_dim, K, N, B)
    input = (; pos, rbf)

    @testset "Parity vs reference Julia" begin
        out, _ = layer(input, ps, st)
        ref_out = RefMPNN.project_edge_embeddings(permutedims(pos[:, :, :, 1], (3, 2, 1)),
                                              permutedims(rbf[:, :, :, 1], (3, 2, 1)), ref)
        @test lux_to_ref_edges(out) ≈ ref_out.E_norm atol=1e-3
    end

    @testset "Type stability" begin
        @test_nowarn @inferred layer(input, ps, st)
    end

    @testset "Shape / finiteness" begin
        out, _ = layer(input, ps, st)
        @test size(out) == (out_dim, K, N, B)
        @test all(isfinite, out)
    end
end
