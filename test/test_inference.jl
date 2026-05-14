using Test
using Lux
using Random
using LuxProteinMPNN: ProteinMPNN, ProteinMPNNInput, score, sample

@testset "Inference Pipeline" begin
    rng = Random.default_rng()
    Random.seed!(rng, 1234)
    
    node_dims = 128
    edge_dims = 128
    N = 10
    B = 1
    
    model = ProteinMPNN(node_dims, edge_dims; k_neighbors=8)
    ps, st = Lux.setup(rng, model)
    
    # Mock Input
    X = randn(Float32, 3, 4, N, B)
    mask = ones(Float32, N, B)
    residue_idx = reshape(collect(1:N), N, 1)
    chain_idx = ones(Int, N, B)
    S = rand(1:20, N, B)
    
    input = ProteinMPNNInput(X, mask, residue_idx, chain_idx, S)
    
    @testset "Scoring" begin
        logits, _ = score(model, ps, st, input)
        @test size(logits) == (21, N, B)
        @test !any(isnan, logits)
    end
    
    @testset "Sampling" begin
        # input without S for sampling
        input_sample = ProteinMPNNInput(X, mask, residue_idx, chain_idx, nothing)
        S_sampled, _ = sample(model, ps, st, input_sample; temperature=1.0f0, rng=rng)
        
        @test size(S_sampled) == (N, B)
        @test all(1 .<= S_sampled .<= 21)
    end
end
