# Tests for src/inference.jl — score / sample / tied_sample / conditional_logits+probs / unconditional_logits+probs.
if !@isdefined(TEST_SETUP_LOADED)
    let d = @__DIR__
        while !isfile(joinpath(d, "testsetup.jl")) && d != dirname(d); d = dirname(d); end
        include(joinpath(d, "testsetup.jl"))
    end
end

@testset "inference" begin
    C, K, N, B = 128, 8, 10, 3
    sm = synced_models(; C, K)
    model, ps, st = sm.model, sm.ps, sm.st
    X = randn(sm.rng, Float32, 3, 4, N, B)
    mask = trues(N, B)
    residue_idx = stack([collect(1:N) for _ in 1:B], dims=2)
    chain_idx = ones(Int, N, B)
    S = rand(sm.rng, 1:21, N, B)
    valid_logits(l) = size(l) == (21, N, B) && all(isfinite, l) &&
        all(abs.(sum(exp.(Lux.logsoftmax(l; dims=1)); dims=1) .- 1.0f0) .< 1.0f-4)
    valid_probs(p) = size(p) == (21, N, B) && all(isfinite, p) && all(≥(0.0f0), p) &&
        all(abs.(sum(p; dims=1) .- 1.0f0) .< 1.0f-4)

    @testset "score" begin
        logits, st2 = score(model, ps, st, ProteinMPNNInput(X, mask, residue_idx, chain_idx, S))
        @test valid_logits(logits)
        @test st2.E_idx !== nothing               # returns completed state
        @test_throws ArgumentError score(model, ps, st, ProteinMPNNInput(X, mask, residue_idx, chain_idx, nothing))
    end

    @testset "sample: valid sequence + reproducible via state" begin
        input = ProteinMPNNInput(X, mask, residue_idx, chain_idx, nothing)
        st_c = update_state(model, st, input)      # fix randomness in state
        seq1, _ = sample(model, ps, st_c, input; temperature=0.1f0)
        seq2, _ = sample(model, ps, st_c, input; temperature=0.1f0)
        @test size(seq1) == (N, B)
        @test all(1 .<= seq1 .<= 21)
        @test seq1 == seq2                         # same completed state → reproducible
        @test valid_logits(score(model, ps, st, ProteinMPNNInput(X, mask, residue_idx, chain_idx, seq1))[1])
    end

    @testset "sample: constraints" begin
        input = ProteinMPNNInput(X, mask, residue_idx, chain_idx, S)
        omit = falses(21, N, B); omit[10, :, :] .= true
        s_omit, _ = sample(model, ps, st, input; omit_AA_mask=omit)
        @test all(s_omit .!= 10)
        cm = trues(N, B); cm[2, :] .= false
        s_lock, _ = sample(model, ps, st, input; chain_mask=cm)
        @test all(s_lock[2, b] == S[2, b] for b in 1:B)
    end

    @testset "tied_sample: tied positions agree" begin
        ties = [[1, 2, 3], [5, 6, 7]]
        input = ProteinMPNNInput(X, mask, residue_idx, chain_idx, nothing)
        seq, _ = tied_sample(model, ps, st, input; tied_positions=ties, temperature=0.1f0)
        @test size(seq) == (N, B)
        @test all(1 .<= seq .<= 21)
        for g in ties, b in 1:B
            @test all(seq[p, b] == seq[g[1], b] for p in g)
        end
    end

    @testset "conditional/unconditional logits + probs" begin
        cond_in = ProteinMPNNInput(X, mask, residue_idx, chain_idx, S)
        uncond_in = ProteinMPNNInput(X, mask, residue_idx, chain_idx, nothing)
        # *_logits return raw logits; *_probs are their softmax (normalised distributions).
        @test valid_logits(conditional_logits(model, ps, st, cond_in)[1])
        @test valid_logits(unconditional_logits(model, ps, st, uncond_in)[1])
        @test valid_probs(conditional_probs(model, ps, st, cond_in)[1])
        @test valid_probs(unconditional_probs(model, ps, st, uncond_in)[1])
    end

    @testset "Serial decoder matches parallel scoring" begin
        # Record the logits before sampling, without changing the model's parameters or state.
        steps = Array{Float32,3}[]
        function record(x, p, s)
            y, s = model.W_out(x, p, s)
            push!(steps, y)
            return y, s
        end
        probe = LuxProteinMPNN.ProteinMPNN(model.W_s, model.edge_projection, model.W_e,
            model.encoder, model.decoder, record, model.k_neighbors, model.ca_only)

        # Force the known sequence in a different order for each batch element.
        order = stack([circshift(1:N, b) for b in 1:B])
        input = ProteinMPNNInput(X, mask, residue_idx, chain_idx, S; decoding_order=order)
        expected, cached = score(model, ps, st, input)
        sample(probe, ps, cached, input; chain_mask=falses(N, B))
        ordered = stack([expected[:, order[:, b], b] for b in 1:B])
        @test maximum(abs, cat(steps...; dims=2) - ordered) < 1f-5

        # Tied positions share a rank, so neither sees the other during scoring.
        empty!(steps)
        input = ProteinMPNNInput(X, mask, residue_idx, chain_idx; decoding_order=residue_idx)
        seq, cached = tied_sample(probe, ps, st, input; tied_positions=[[1, 2]])
        ranks = copy(cached.order_rank)
        ranks[2, :] .= 1
        scored = ProteinMPNNInput(X, mask, residue_idx, chain_idx, seq; decoding_order=residue_idx)
        expected, _ = score(model, ps, merge(cached, (; order_rank=ranks)), scored)
        @test maximum(abs, cat(steps...; dims=2) - expected) < 1f-5

        @test vec(LuxProteinMPNN._group_rank([[2, 1], [4, 3]], 4, 1; ordered_ties=true)) == [2, 1, 4, 3]
        @test_throws ArgumentError tied_sample(model, ps, st, input;
            tied_positions=[[1, 2], [2, 3]], ordered_ties=true)

        # One ordered group sees earlier hidden states but no sequence embeddings.
        empty!(steps)
        seq = ones(Int, N, B)
        input = ProteinMPNNInput(X, mask, residue_idx, chain_idx, seq; decoding_order=residue_idx)
        _, cached = tied_sample(probe, ps, st, input; tied_positions=[collect(N:-1:1)],
                                ordered_ties=true, chain_mask=falses(N, B))
        @test cached.order_rank == residue_idx
        reverse_order = reverse(residue_idx; dims=1)
        scored = ProteinMPNNInput(X, mask, residue_idx, chain_idx, seq; decoding_order=reverse_order)
        no_seq = merge(ps, (; W_s=merge(ps.W_s, (; weight=zero(ps.W_s.weight)))))
        expected, _ = score(model, no_seq, st, scored)
        @test maximum(abs, cat(steps...; dims=2) - reverse(expected; dims=2)) < 1f-5
    end
end
