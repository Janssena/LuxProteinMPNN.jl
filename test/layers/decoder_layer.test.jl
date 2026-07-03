# Tests for src/layers/decoder_layer.jl — parity vs PyTorch, type-stability, and behaviour across
# causal/node-mask settings. Run via runtests.jl or standalone.
if !@isdefined(TEST_SETUP_LOADED)
    let d = @__DIR__
        while !isfile(joinpath(d, "testsetup.jl")) && d != dirname(d); d = dirname(d); end
        include(joinpath(d, "testsetup.jl"))
    end
end

@testset "DecoderLayer" begin
    C, K, N, B = 128, 8, 10, 3
    sm = synced_models(; C, K)
    inp = make_input(N, B; K)
    model, ps, st, py = sm.model, sm.ps, sm.st, sm.py

    E_idx = get_knn_indices(backbone_atoms_with_cb(inp.X).CA, inp.mask, K)
    mask_attend = mask_attend_from_mask(inp.mask, E_idx)
    h_V0 = zeros(Float32, C, N, B)
    py_E, py_E_idx = let f = py.features(inp.X_py, inp.mask_py, inp.residue_idx_py, inp.chain_idx_py)
        f[1], f[2]
    end

    # Run both encoders to get a realistic decoder input (node/edge encodings).
    ej = (; node=h_V0, edge=permutedims(py.W_e(py_E.contiguous()).detach().numpy(), (4, 3, 2, 1)),
          neighbor_idxs=E_idx, node_mask=inp.mask, attn_mask=mask_attend)
    for l in 1:3
        ej, _ = model.encoder.layers[Symbol("layer_$l")](ej, ps.encoder[Symbol("layer_$l")], st.encoder[Symbol("layer_$l")])
    end
    h_V_enc, h_E_enc = ej.node, ej.edge
    hv_py = to_py(permutedims(h_V0, (3, 2, 1))); he_py = py.W_e(py_E.contiguous())
    pma = inp.mask_py.unsqueeze(-1) * mpnn_utils.gather_nodes(inp.mask_py.unsqueeze(-1), py_E_idx).squeeze(-1)
    for l in 1:3
        out = py.encoder_layers[l](hv_py, he_py, py_E_idx, inp.mask_py, pma); hv_py, he_py = out[1], out[2]
    end

    # Causal mask from a random decoding order.
    order = randperm(sm.rng, N)
    order_rank = zeros(Int, N, B); for b in 1:B; order_rank[order, b] .= 1:N; end
    neighbor_rank = dropdims(gather_neighbors(reshape(order_rank, 1, N, B), E_idx), dims=1)
    mask_bw = (neighbor_rank .< reshape(order_rank, 1, N, B)) .& mask_attend
    h_S = randn(sm.rng, Float32, C, N, B)

    dec_in = (; node=h_V_enc, edge=h_E_enc, seq=h_S, neighbor_idxs=E_idx,
              node_mask=inp.mask, causal_mask=mask_bw, enc_node=h_V_enc)

    @testset "Parity vs PyTorch (layer 1)" begin
        out, _ = model.decoder.layer_1(dec_in, ps.decoder.layer_1, st.decoder.layer_1)
        h_S_py = to_py(permutedims(h_S, (3, 2, 1)))
        E_py = to_py(permutedims(E_idx, (3, 2, 1)) .- 1)
        hSnb = mpnn_utils.gather_nodes(h_S_py, E_py)
        hVnb = mpnn_utils.gather_nodes(hv_py, E_py)
        mbw = to_py(Float32.(permutedims(mask_bw, (3, 2, 1)))).unsqueeze(-1)
        h_ESV = mbw * torch.cat([he_py, hSnb, hVnb], dim=-1) +
                (1.0f0 - mbw) * torch.cat([he_py, torch.zeros_like(hSnb), hVnb], dim=-1)
        py_out = py.decoder_layers[1](hv_py, h_ESV, mask_V=inp.mask_py)
        @test out.node ≈ py_nodes(py_out)
    end

    @testset "Type stability" begin
        @test_nowarn @inferred model.decoder.layer_1(dec_in, ps.decoder.layer_1, st.decoder.layer_1)
    end

    @testset "Causal / node-mask settings" begin
        for causal_mask in (mask_bw, trues(K, N, B)), node_mask in (inp.mask, nothing)
            out, _ = model.decoder.layer_1((; node=h_V_enc, edge=h_E_enc, seq=h_S, neighbor_idxs=E_idx,
                                             node_mask, causal_mask, enc_node=h_V_enc),
                                            ps.decoder.layer_1, st.decoder.layer_1)
            @test size(out.node) == size(h_V_enc)
            @test all(isfinite, out.node)
        end
    end
end
