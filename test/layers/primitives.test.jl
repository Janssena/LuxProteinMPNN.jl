# Tests for src/layers/primitives.jl (MessageMLP, PositionWiseFF). The MLPs use Lux's tanh GELU
# vs the reference's exact-erf GELU, so parity is compared at ~1% relative tolerance.
if !@isdefined(TEST_SETUP_LOADED)
    let d = @__DIR__
        while !isfile(joinpath(d, "testsetup.jl")) && d != dirname(d); d = dirname(d); end
        include(joinpath(d, "testsetup.jl"))
    end
end

@testset "primitives" begin
    C, N, B = 128, 10, 1
    rng = Random.default_rng(); Random.seed!(rng, 42)

    @testset "PositionWiseFF vs reference (tanh vs erf ≈ 1%)" begin
        ff = PositionWiseFF(C, C)
        ps, st = Lux.setup(rng, ff)
        ref = RefMPNN.PositionWiseFFParams(randn(Float32, C, C * 4), randn(Float32, C * 4),
                                       randn(Float32, C * 4, C), randn(Float32, C))
        sync_ff!(ref, ps)
        x = randn(rng, Float32, C, N, B)
        out, _ = ff(x, ps, st)
        ref_out = RefMPNN.positionwise_ff(lux_to_ref_nodes(x), ref)
        @test lux_to_ref_nodes(out) ≈ ref_out rtol=1e-2
        @test all(isfinite, out)
    end

    @testset "MessageMLP shape / finiteness" begin
        m = MessageMLP(3C, C)
        ps, st = Lux.setup(rng, m)
        x = randn(rng, Float32, 3C, 8, N, B)
        out, _ = m(x, ps, st)
        @test size(out) == (C, 8, N, B)
        @test all(isfinite, out)
        @test_nowarn @inferred m(x, ps, st)
    end
end
