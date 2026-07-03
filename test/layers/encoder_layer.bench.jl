# Benchmark src/layers/encoder_layer.jl — Julia encoder stack vs reference Julia and PyTorch.
if !@isdefined(TEST_SETUP_LOADED)
    let d = @__DIR__
        while !isfile(joinpath(d, "testsetup.jl")) && d != dirname(d); d = dirname(d); end
        include(joinpath(d, "testsetup.jl"))
    end
end

println("\n== EncoderLayer (3-layer stack) ==")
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
        hv0 = to_py(permutedims(h_V0, (3, 2, 1))); he0 = py.W_e(py_E.contiguous())
        pma = inp.mask_py.unsqueeze(-1) * mpnn_utils.gather_nodes(inp.mask_py.unsqueeze(-1), py_E_idx).squeeze(-1)
        jl() = model.encoder(enc, ps.encoder, st.encoder)
        pyf = function ()
            hv, he = hv0, he0
            for l in 1:3
                o = py.encoder_layers[l](hv, he, py_E_idx, inp.mask_py, pma); hv, he = o[1], o[2]
            end
            hv
        end
        # reference Julia
        refp = ref_params_from_lux(ps; K)
        rV0 = lux_to_ref_nodes(h_V0); rE0 = lux_to_ref_edges(h_E0); rEi = permutedims(E_idx[:, :, 1], (2, 1))
        maskv = Float32.(inp.mask[:, 1]); rma = Float32.(permutedims(mask_attend[:, :, 1], (2, 1)))
        refjl() = RefMPNN.encoder_stack_forward(rV0, rE0, rEi, maskv, rma, refp.enc_layers)
        bench_row("N=$N", jl; RefJulia=refjl, PyTorch=pyf)
    end
end
