# Benchmark src/layers/edge_projection.jl — Julia vs reference Julia and PyTorch.
# The upstream PyTorch model folds positional embedding into ProteinFeatures, so there is no
# drop-in module; the PyTorch column reproduces the same op sequence (linear -> cat -> linear ->
# layernorm) with matching dims as a wall-time reference.
if !@isdefined(TEST_SETUP_LOADED)
    let d = @__DIR__
        while !isfile(joinpath(d, "testsetup.jl")) && d != dirname(d); d = dirname(d); end
        include(joinpath(d, "testsetup.jl"))
    end
end

println("\n== EdgeProjection ==")
let K = 30, B = 1, pos_dim = 66, rbf_dim = 400, out_dim = 128
    for N in (100, 200)
        rng = Random.default_rng(); Random.seed!(rng, 42)
        layer = EdgeProjection(pos_dim, rbf_dim, out_dim); ps, st = Lux.setup(rng, layer)
        ref = RefMPNN.EdgeProjectionParams(randn(Float32, pos_dim, 16), randn(Float32, 16),
                                       randn(Float32, 16 + rbf_dim, out_dim), randn(Float32, out_dim), randn(Float32, out_dim))
        sync_edge_proj!(ref, ps)
        pos = rand(Float32, pos_dim, K, N, B); rbf = rand(Float32, rbf_dim, K, N, B)
        rp = permutedims(pos[:, :, :, 1], (3, 2, 1)); rr = permutedims(rbf[:, :, :, 1], (3, 2, 1))
        # PyTorch: same op sequence, (B,N,K,dim) layout.
        lin1 = torch.nn.Linear(pos_dim, 16); lin2 = torch.nn.Linear(16 + rbf_dim, out_dim, bias=false)
        ln = torch.nn.LayerNorm(out_dim); lin1.eval(); lin2.eval(); ln.eval()
        pos_py = to_py(permutedims(pos, (4, 3, 2, 1))); rbf_py = to_py(permutedims(rbf, (4, 3, 2, 1)))
        bench_row("N=$N", () -> layer((; pos, rbf), ps, st);
                  RefJulia=() -> RefMPNN.project_edge_embeddings(rp, rr, ref),
                  PyTorch=() -> ln(lin2(torch.cat((lin1(pos_py), rbf_py), dim=-1))))
    end
end
