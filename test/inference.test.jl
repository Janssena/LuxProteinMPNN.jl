# Tests for src/inference.jl — score / sample / tied_sample / conditional_logits+probs / unconditional_logits+probs.
# Run without either reference checkout with `julia --project=. test/inference.test.jl`.
using Test, Lux, Random, LuxProteinMPNN
import LuxProteinMPNN: update_state

@testset "inference" begin
    C, K, N, B = 128, 8, 10, 3
    rng = Random.default_rng(); Random.seed!(rng, 42)
    model = LuxProteinMPNN.ProteinMPNN(C, C; k_neighbors=K)
    ps, st = Lux.setup(rng, model)
    X = randn(rng, Float32, 3, 4, N, B)
    mask = trues(N, B)
    residue_idx = stack([collect(1:N) for _ in 1:B], dims=2)
    chain_idx = ones(Int, N, B)
    S = rand(rng, 1:21, N, B)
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
end
