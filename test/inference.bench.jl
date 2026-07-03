# Benchmark src/inference.jl — autoregressive sampling, Julia vs reference Julia and PyTorch.
if !@isdefined(TEST_SETUP_LOADED)
    let d = @__DIR__
        while !isfile(joinpath(d, "testsetup.jl")) && d != dirname(d); d = dirname(d); end
        include(joinpath(d, "testsetup.jl"))
    end
end

println("\n== sample (autoregressive) ==")
let C = 128, K = 30
    z21 = np.zeros(21, dtype="float32")
    for N in (100, 200)
        sm = synced_models(; C, K); inp = make_input(N, 1; K)
        input = ProteinMPNNInput(inp.X, inp.mask, inp.residue_idx, inp.chain_idx, nothing)
        st_c = update_state(sm.model, sm.st, input)
        randn_py = torch.randn(1, N).to(torch.float32); chM = torch.ones_like(inp.mask_py)
        jl() = sample(sm.model, sm.ps, st_c, input; temperature=0.1f0)
        pyf() = sm.py.sample(inp.X_py, randn_py, inp.S_py, chM, inp.chain_idx_py, inp.residue_idx_py,
                             mask=inp.mask_py, temperature=0.1f0, chain_M_pos=chM,
                             omit_AAs_np=z21, bias_AAs_np=z21, bias_by_res=torch.zeros(1, N, 21))
        # reference Julia autoregressive sampling from the same weights.
        refp = ref_params_from_lux(sm.ps; K)
        Xr = lux_to_ref_coords(inp.X); maskv = Float32.(inp.mask[:, 1])
        residv = Int.(inp.residue_idx[:, 1]); chainv = Int.(inp.chain_idx[:, 1]); order_j = collect(1:N)
        refjl() = RefMPNN.sample_with_gumbel(refp, Xr, maskv, residv, chainv; decoding_order=order_j, temperature=0.1)
        bench_row("N=$N", jl; RefJulia=refjl, PyTorch=pyf)
    end
end
