# Benchmark src/layers/primitives.jl — PositionWiseFF Julia vs reference Julia.
if !@isdefined(TEST_SETUP_LOADED)
    let d = @__DIR__
        while !isfile(joinpath(d, "testsetup.jl")) && d != dirname(d); d = dirname(d); end
        include(joinpath(d, "testsetup.jl"))
    end
end

println("\n== PositionWiseFF ==")
let C = 128, B = 1
    for N in (100, 200)
        rng = Random.default_rng(); Random.seed!(rng, 42)
        ff = PositionWiseFF(C, C); ps, st = Lux.setup(rng, ff)
        ref = RefMPNN.PositionWiseFFParams(randn(Float32, C, C * 4), randn(Float32, C * 4),
                                       randn(Float32, C * 4, C), randn(Float32, C))
        sync_ff!(ref, ps)
        pw = mpnn_utils.PositionWiseFeedForward(C, C * 4); pw.eval()
        x = randn(Float32, C, N, B); rx = lux_to_ref_nodes(x)
        x_py = to_py(permutedims(x, (3, 2, 1)))    # (B, N, C)
        bench_row("N=$N", () -> ff(x, ps, st);
                  RefJulia=() -> RefMPNN.positionwise_ff(rx, ref),
                  PyTorch=() -> pw(x_py))
    end
end
