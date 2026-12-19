# Tests for src/models/protein_mpnn.jl — model assembly, state completion, and the scoring forward
# (structural: shapes/finiteness/constraints; Python edge features aren't directly comparable).
if !@isdefined(TEST_SETUP_LOADED)
    let d = @__DIR__
        while !isfile(joinpath(d, "testsetup.jl")) && d != dirname(d); d = dirname(d); end
        include(joinpath(d, "testsetup.jl"))
    end
end

using SpecialFunctions: erf

@testset "ProteinMPNN model" begin
    C, K, N, B = 128, 8, 10, 3
    sm = synced_models(; C, K)
    model, ps, st, py = sm.model, sm.ps, sm.st, sm.py
    inp = make_input(N, B; K)
    input = ProteinMPNNInput(inp.X, inp.mask, inp.residue_idx, inp.chain_idx, inp.seq)

    @testset "k-NN parity vs PyTorch (features)" begin
        E_jl = get_knn_indices(backbone_atoms_with_cb(inp.X).CA, inp.mask, K)
        py_E_idx = py.features(inp.X_py, inp.mask_py, inp.residue_idx_py, inp.chain_idx_py)[2]
        @test E_jl == permutedims(py_E_idx.detach().numpy(), (3, 2, 1)) .+ 1
    end

    @testset "update_state completes buffers" begin
        st2 = update_state(model, st, input)
        @test st2.E_idx !== nothing
        @test size(st2.E_idx) == (K, N, B)
        @test st2.order_rank !== nothing
        @test size(st2.epsilon) == (21, N, B)
    end

    @testset "forward: shape, finiteness, returns complete state" begin
        logits, st2 = model(input, ps, st)
        @test size(logits) == (21, N, B)
        @test all(isfinite, logits)
        @test st2.E_idx !== nothing        # state completed and returned
        lp = Lux.logsoftmax(logits; dims=1)
        @test all(abs.(sum(exp.(lp); dims=1) .- 1.0f0) .< 1.0f-5)
    end

    @testset "forward finite under random-valid mask" begin
        m = rand(sm.rng, Bool, N, B); m[1, :] .= true
        logits, _ = model(ProteinMPNNInput(inp.X, m, inp.residue_idx, inp.chain_idx, inp.seq), ps, st)
        @test all(isfinite, logits)
    end

    @testset "CA-only model: full parity vs PyTorch ca_only" begin
        Nc, Bc = 24, 1
        cm = synced_models(; C, K, ca_only=true)
        cmodel, cps, cst, cpy = cm.model, cm.ps, cm.st, cm.py
        Xc = randn(cm.rng, Float32, 3, 4, Nc, Bc)
        maskc = trues(Nc, Bc); ridxc = repeat(1:Nc, 1, Bc); cidxc = ones(Int, Nc, Bc)
        Sc = rand(cm.rng, 1:21, Nc, Bc); orderc = repeat(1:Nc, 1, Bc)
        cinput = ProteinMPNNInput(Xc, maskc, ridxc, cidxc, Sc; decoding_order=orderc)

        Ca_py = to_py(permutedims(Xc[:, 2, :, :], (3, 2, 1)))   # PyTorch CA model takes Cα (B,N,3)
        mask_py = to_py(Float32.(maskc')); ridx_py = to_py(collect(ridxc'))
        cidx_py = to_py(Float32.(cidxc')); S_py = to_py(collect((Sc .- 1)'))
        randn_py = torch.zeros(Bc, Nc); chM = torch.ones_like(mask_py)
        order_py = to_py(collect((orderc .- 1)'))

        # k-NN order matches PyTorch exactly (Cα distances), so gathered features line up.
        E_jl = get_knn_indices(Xc[:, 2, :, :], maskc, K)
        E_py = permutedims(cpy.features(Ca_py, mask_py, ridx_py, cidx_py)[2].detach().numpy(), (3, 2, 1)) .+ 1
        @test E_jl == E_py

        # Edge embedding (the new CA feature pipeline) matches the reference features output.
        st_c = update_state(cmodel, cst, cinput)
        h_E0, _ = cmodel.edge_projection(LuxProteinMPNN._edge_inputs(cmodel, cinput, st_c.E_idx),
                                         cps.edge_projection, cst.edge_projection)
        E_pyv = permutedims(cpy.features(Ca_py, mask_py, ridx_py, cidx_py)[1].detach().numpy(), (4, 3, 2, 1))
        @test maximum(abs.(h_E0 .- E_pyv)) < 1.0f-4

        # Full forward log-probabilities match PyTorch (encoder + decoder + W_out).
        logits, _ = score(cmodel, cps, cst, cinput)
        lp_jl = Lux.logsoftmax(logits; dims=1)
        lp_py = permutedims(
            cpy(Ca_py, S_py, mask_py, chM, ridx_py, cidx_py, randn_py;
                use_input_decoding_order=true, decoding_order=order_py).detach().numpy(), (3, 2, 1))
        @test maximum(abs.(lp_jl .- lp_py)) < 2.0f-3

        @test cmodel === LuxProteinMPNN.ProteinMPNN(C, C; k_neighbors=K, ca_only=true, gelu=Lux.gelu)
        # Use the same weights and state with the reference's error-function GELU.
        gelu_erf(x) = x * (1 + erf(x / sqrt(2f0))) / 2
        exact = LuxProteinMPNN.ProteinMPNN(C, C; k_neighbors=K, ca_only=true, gelu=gelu_erf)
        logits_erf, _ = score(exact, cps, cst, cinput)
        @test maximum(abs, Lux.logsoftmax(logits_erf; dims=1) - lp_py) < 1f-4
    end
end
