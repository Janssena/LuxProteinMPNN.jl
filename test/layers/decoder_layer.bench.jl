# Benchmark src/layers/decoder_layer.jl — Julia decoder stack vs reference Julia and PyTorch.
if !@isdefined(TEST_SETUP_LOADED)
    let d = @__DIR__
        while !isfile(joinpath(d, "testsetup.jl")) && d != dirname(d); d = dirname(d); end
        include(joinpath(d, "testsetup.jl"))
    end
end

println("\n== DecoderLayer (3-layer stack) ==")
let C = 128, K = 30
    for N in (100, 200)
        sm = synced_models(; C, K); inp = make_input(N, 1; K)
        model, ps, st, py = sm.model, sm.ps, sm.st, sm.py
        E_idx = get_knn_indices(backbone_atoms_with_cb(inp.X).CA, inp.mask, K)
        mask_attend = mask_attend_from_mask(inp.mask, E_idx)
        h_V0 = zeros(Float32, C, N, 1)
        py_E, py_E_idx = let f = py.features(inp.X_py, inp.mask_py, inp.residue_idx_py, inp.chain_idx_py); f[1], f[2] end
        h_E0 = permutedims(py.W_e(py_E.contiguous()).detach().numpy(), (4, 3, 2, 1))
        enc = (; node=h_V0, edge=h_E0, neighbor_idxs=E_idx, node_mask=inp.mask, attn_mask=mask_attend)
        (h_V_enc, h_E_enc, _, _, _), _ = model.encoder(enc, ps.encoder, st.encoder)
        order = randperm(sm.rng, N); order_rank = zeros(Int, N, 1); order_rank[order, 1] .= 1:N
        nbr_rank = dropdims(gather_neighbors(reshape(order_rank, 1, N, 1), E_idx), dims=1)
        mask_bw = (nbr_rank .< reshape(order_rank, 1, N, 1)) .& mask_attend
        h_S = randn(sm.rng, Float32, C, N, 1)
        dec = (; node=h_V_enc, edge=h_E_enc, seq=h_S, neighbor_idxs=E_idx, node_mask=inp.mask, causal_mask=mask_bw, enc_node=h_V_enc)

        # Python encoder outputs + fixed h_ESV (recomputed per layer for fairness).
        hv, he = to_py(permutedims(h_V0, (3, 2, 1))), py.W_e(py_E.contiguous())
        pma = inp.mask_py.unsqueeze(-1) * mpnn_utils.gather_nodes(inp.mask_py.unsqueeze(-1), py_E_idx).squeeze(-1)
        for l in 1:3; o = py.encoder_layers[l](hv, he, py_E_idx, inp.mask_py, pma); hv, he = o[1], o[2] end
        hSpy = to_py(permutedims(h_S, (3, 2, 1)))
        h_ES = mpnn_utils.cat_neighbors_nodes(hSpy, he, py_E_idx)
        h_EXV = mpnn_utils.cat_neighbors_nodes(hv, mpnn_utils.cat_neighbors_nodes(torch.zeros_like(hSpy), he, py_E_idx), py_E_idx)
        mbw = to_py(Float32.(permutedims(mask_bw, (3, 2, 1)))).unsqueeze(-1)
        fw = (1.0f0 - mbw) * h_EXV

        jl() = model.decoder(dec, ps.decoder, st.decoder)
        pyf = function ()
            h = hv
            for l in 1:3
                hesv = mbw * mpnn_utils.cat_neighbors_nodes(h, h_ES, py_E_idx) + fw
                h = py.decoder_layers[l](h, hesv, mask_V=inp.mask_py)
            end
            h
        end
        # reference Julia: conditional (causal) decoder stack from the same weights.
        refp = ref_params_from_lux(ps; K)
        rVenc = lux_to_ref_nodes(h_V_enc); rEenc = lux_to_ref_edges(h_E_enc)
        rEi = permutedims(E_idx[:, :, 1], (2, 1)); maskv = Float32.(inp.mask[:, 1])
        rS = lux_to_ref_nodes(h_S); ar = RefMPNN.get_ar_mask(order)
        refjl() = RefMPNN._decoder_conditional_forward(rVenc, rEenc, rEi, maskv, rS, refp.dec_layers, ar)
        bench_row("N=$N", jl; RefJulia=refjl, PyTorch=pyf)
    end
end
