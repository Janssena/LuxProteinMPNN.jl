# Tests for src/layers/encoder_layer.jl — parity vs PyTorch, type-stability, and behaviour across
# mask settings. Run via runtests.jl, or standalone (the guard loads the shared test setup).
if !@isdefined(TEST_SETUP_LOADED)
    let d = @__DIR__
        while !isfile(joinpath(d, "testsetup.jl")) && d != dirname(d); d = dirname(d); end
        include(joinpath(d, "testsetup.jl"))
    end
end

@testset "EncoderLayer" begin
    C, K = 128, 8
    sm = synced_models(; C, K)
    inp = make_input(10, 3; K)
    model, ps, st, py = sm.model, sm.ps, sm.st, sm.py

    # Shared inputs: k-NN graph + edge features (after W_e) on both backends.
    E_idx = get_knn_indices(backbone_atoms_with_cb(inp.X).CA, inp.mask, K)
    mask_attend = mask_attend_from_mask(inp.mask, E_idx)
    h_V0 = zeros(Float32, C, size(inp.X, 3), size(inp.X, 4))
    py_E, py_E_idx = let f = py.features(inp.X_py, inp.mask_py, inp.residue_idx_py, inp.chain_idx_py)
        f[1], f[2]
    end
    h_E0 = permutedims(py.W_e(py_E.contiguous()).detach().numpy(), (4, 3, 2, 1))

    layer1 = model.encoder.layers.layer_1
    enc_in = (; node=h_V0, edge=h_E0, neighbor_idxs=E_idx, node_mask=inp.mask, attn_mask=mask_attend)

    @testset "Parity vs PyTorch (3-layer stack)" begin
        ej = enc_in
        for l in 1:3
            ej, _ = model.encoder.layers[Symbol("layer_$l")](ej, ps.encoder[Symbol("layer_$l")], st.encoder[Symbol("layer_$l")])
        end
        hv = to_py(permutedims(h_V0, (3, 2, 1)))
        he = py.W_e(py_E.contiguous())
        pma = inp.mask_py.unsqueeze(-1) * mpnn_utils.gather_nodes(inp.mask_py.unsqueeze(-1), py_E_idx).squeeze(-1)
        for l in 1:3
            out = py.encoder_layers[l](hv, he, py_E_idx, inp.mask_py, pma)
            hv, he = out[1], out[2]
        end
        @test ej.node ≈ py_nodes(hv)
        @test ej.edge ≈ py_edges(he)
    end

    @testset "Type stability" begin
        @test_nowarn @inferred layer1(enc_in, ps.encoder.layer_1, st.encoder.layer_1)
    end

    @testset "Mask settings" begin
        rand_mask = rand(sm.rng, Bool, 10, 3); rand_mask[1, :] .= true
        for node_mask in (inp.mask, rand_mask, nothing), attn_mask in (mask_attend, nothing)
            out, _ = layer1((; node=h_V0, edge=h_E0, neighbor_idxs=E_idx, node_mask, attn_mask),
                            ps.encoder.layer_1, st.encoder.layer_1)
            @test size(out.node) == size(h_V0)
            @test size(out.edge) == size(h_E0)
            @test all(isfinite, out.node)
            @test all(isfinite, out.edge)
        end
    end
end
