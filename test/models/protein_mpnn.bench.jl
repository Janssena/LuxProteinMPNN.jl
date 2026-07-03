# Benchmark src/models/protein_mpnn.jl — full scoring forward, Julia vs reference Julia and PyTorch.
if !@isdefined(TEST_SETUP_LOADED)
    let d = @__DIR__
        while !isfile(joinpath(d, "testsetup.jl")) && d != dirname(d); d = dirname(d); end
        include(joinpath(d, "testsetup.jl"))
    end
end

println("\n== ProteinMPNN score (full forward) ==")
let C = 128, K = 30
    for N in (100, 200)
        sm = synced_models(; C, K); inp = make_input(N, 1; K)
        input = ProteinMPNNInput(inp.X, inp.mask, inp.residue_idx, inp.chain_idx, inp.seq)
        st_c = update_state(sm.model, sm.st, input)     # complete state once for fair timing
        randn_py = torch.randn(1, N).to(torch.float32); chM = torch.ones_like(inp.mask_py)
        order = torch.argsort((chM + 0.0001f0) * torch.abs(randn_py))
        jl() = score(sm.model, sm.ps, st_c, input)
        pyf() = sm.py(inp.X_py, inp.S_py, inp.mask_py, chM, inp.residue_idx_py, inp.chain_idx_py, randn_py,
                      use_input_decoding_order=true, decoding_order=order)
        # reference Julia (S is 0-based in the reference alphabet).
        refp = ref_params_from_lux(sm.ps; K)
        Xr = lux_to_ref_coords(inp.X); maskv = Float32.(inp.mask[:, 1])
        residv = Int.(inp.residue_idx[:, 1]); chainv = Int.(inp.chain_idx[:, 1])
        Sv = Int.(inp.seq[:, 1]) .- 1; order_j = collect(1:N)
        refjl() = RefMPNN.score_logits(refp, Xr, maskv, residv, chainv; S=Sv, decoding_order=order_j)
        bench_row("N=$N", jl; RefJulia=refjl, PyTorch=pyf)
    end
end
