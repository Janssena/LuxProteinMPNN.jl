# Benchmark src/features/extraction.jl — RBF feature construction (the feature-extraction hotspot).
# The full Julia edge-feature pipeline isn't comparable to PyTorch's, so we time Julia across sizes
# and compare rbf_encode to its PyTorch standalone.
if !@isdefined(TEST_SETUP_LOADED)
    let d = @__DIR__
        while !isfile(joinpath(d, "testsetup.jl")) && d != dirname(d); d = dirname(d); end
        include(joinpath(d, "testsetup.jl"))
    end
end

println("\n== features (RBF / coordinate features) ==")
let K = 30, B = 1
    py = synced_models(; K).py    # PyTorch model for the full feature extractor
    for N in (100, 200)
        inp = make_input(N, B; K)
        atoms = backbone_atoms_with_cb(inp.X)
        E = get_knn_indices(atoms.CA, inp.mask, K)

        # rbf_encode: identical elementwise op across all three impls.
        D = rand(Float32, K, N, B); D_py = to_py(permutedims(D, (3, 2, 1)))
        bench_row("N=$N rbf_encode", () -> rbf_encode(D, 2.0f0, 22.0f0, 16);
                  RefJulia=() -> RefMPNN.rbf_encode(D; D_min=2.0, D_max=22.0, D_count=16),
                  PyTorch=() -> py"rbf_encode_standalone"(D_py, 16, 2.0, 22.0, 16))

        # Full raw edge-feature extraction (kNN + all-pair RBF + positional). The Julia
        # `protein_mpnn_features` skips positional (done later in EdgeProjection), so scopes are
        # close but not identical — this row is a wall-time reference, not a parity check.
        Xr = lux_to_ref_coords(inp.X); mask_ref = Float32.(inp.mask[:, 1])
        resid_ref = Int.(inp.residue_idx[:, 1]); chain_ref = Int.(inp.chain_idx[:, 1])
        bench_row("N=$N feature extraction (full)", () -> protein_mpnn_features(inp.input, K);
                  RefJulia=() -> RefMPNN.raw_edge_features(Xr, mask_ref, resid_ref, chain_ref; top_k=K, num_rbf=16),
                  PyTorch=() -> py.features(inp.X_py, inp.mask_py, inp.residue_idx_py, inp.chain_idx_py))

        # Julia-internal substep (no clean 1:1 counterpart).
        bench_row("N=$N coordinate_rbf_features", () -> coordinate_rbf_features(atoms, E; D_count=16))
    end
end
