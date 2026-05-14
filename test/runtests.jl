using Test
using Lux
using Random
using LinearAlgebra

# Load Lux implementation
using LuxProteinMPNN

# Load Reference implementation
include("../reference/ProteinMPNN.jl/src/ProteinMPNN.jl")
using .ProteinMPNN: ProteinMPNN as Ref

# Load Test Utils
include("test_utils.jl")
using .TestUtils

@testset "LuxProteinMPNN Parity Tests" begin
    rng = Random.default_rng()
    Random.seed!(rng, 1234)
    
    # Test dimensions
    node_dims = 128
    edge_dims = 128
    N = 10
    K = 8
    B = 1
    
    @testset "Features Parity" begin
        # 1. RBF Encode
        D = rand(Float32, K, N, B)
        lux_rbf = LuxProteinMPNN.rbf_encode(D)
        
        # Ref wants (L, K, C) but rbf_encode in ref takes (D) and returns (..., dc)
        # So it's (K, N, dc) or (L, K, dc)
        ref_D = D[:, :, 1] # (K, N)
        ref_rbf = Ref.rbf_encode(ref_D) # (K, N, 16)
        
        @test size(lux_rbf) == (16, K, N, 1)
        @test collect(permutedims(lux_rbf[:, :, :, 1], (2, 3, 1))) ≈ ref_rbf
        
        # 2. Positional Buckets
        offset = rand(-50:50, K, N, B)
        chain = rand(0:1, K, N, B)
        lux_buckets = LuxProteinMPNN.positional_buckets(offset, chain)
        ref_buckets = Ref.positional_buckets(offset[:, :, 1], chain[:, :, 1])
        @test lux_buckets[:, :, 1] == ref_buckets
        
        # 3. Positional One-hot
        lux_pos_oh = LuxProteinMPNN.positional_onehot(lux_buckets)
        ref_pos_oh = Ref.positional_onehot(ref_buckets)
        @test collect(permutedims(lux_pos_oh[:, :, :, 1], (2, 3, 1))) == ref_pos_oh
    end

    @testset "Edge Projection Parity" begin
        # Token embedding dims in Ref: positional (66), rbf (400 -> 16*25)
        pos_dim = 66
        rbf_dim = 400
        out_dim = edge_dims
        
        layer = LuxProteinMPNN.EdgeProjection(pos_dim, rbf_dim, out_dim)
        ps, st = Lux.setup(rng, layer)
        
        ref_layer = Ref.EdgeProjectionParams(
            randn(Float32, pos_dim, 16),
            randn(Float32, 16),
            randn(Float32, 16 + rbf_dim, out_dim),
            randn(Float32, out_dim), randn(Float32, out_dim)
        )
        
        TestUtils.sync_edge_proj!(ref_layer, ps)
        
        pos_oh = rand(Float32, pos_dim, K, N, B)
        rbf = rand(Float32, rbf_dim, K, N, B)
        
        lux_out, _ = layer((pos_oh, rbf), ps, st)
        
        ref_pos_oh = permutedims(pos_oh[:, :, :, 1], (3, 2, 1))
        ref_rbf = permutedims(rbf[:, :, :, 1], (3, 2, 1))
        
        ref_out = Ref.project_edge_embeddings(ref_pos_oh, ref_rbf, ref_layer)
        
        diff = maximum(abs.(TestUtils.lux_to_ref_edges(lux_out) .- ref_out.E_norm))
        @info "Edge Projection Max Diff" diff
        @test TestUtils.lux_to_ref_edges(lux_out) ≈ ref_out.E_norm atol=1e-3
    end
    
    @testset "Encoder Layer Parity" begin
        # Initialize Lux Layer
        layer = LuxProteinMPNN.EncoderLayer(node_dims, edge_dims)
        ps, st = Lux.setup(rng, layer)
        
        # Initialize Reference Struct
        # We need a fixture-like dict or just construct it manually
        # PositionWiseFFParams(W_in_w, W_in_b, W_out_w, W_out_b)
        ref_dense = Ref.PositionWiseFFParams(
            randn(Float32, node_dims, node_dims * 4), randn(Float32, node_dims * 4),
            randn(Float32, node_dims * 4, node_dims), randn(Float32, node_dims)
        )
        ref_layer = Ref.EncLayerParams(
            randn(Float32, node_dims * 2 + edge_dims, node_dims), randn(Float32, node_dims),
            randn(Float32, node_dims, node_dims), randn(Float32, node_dims),
            randn(Float32, node_dims, node_dims), randn(Float32, node_dims),
            randn(Float32, node_dims * 2 + edge_dims, edge_dims), randn(Float32, edge_dims),
            randn(Float32, edge_dims, edge_dims), randn(Float32, edge_dims),
            randn(Float32, edge_dims, edge_dims), randn(Float32, edge_dims),
            randn(Float32, node_dims), randn(Float32, node_dims),
            randn(Float32, node_dims), randn(Float32, node_dims),
            randn(Float32, edge_dims), randn(Float32, edge_dims),
            ref_dense
        )
        
        # Sync Parameters
        TestUtils.sync_enc!(ref_layer, ps)
        
        # Inputs
        h_V = rand(Float32, node_dims, N, B)
        h_E = rand(Float32, edge_dims, K, N, B)
        E_idx = rand(1:N, K, N, B)
        mask_V = ones(Float32, N, B)
        mask_attend = ones(Float32, K, N, B)
        
        # Lux Forward
        (lux_V_out, lux_E_out, _, _, _), _ = layer((h_V, h_E, E_idx, mask_V, mask_attend), ps, st)
        
        # Ref Forward
        # Ref wants h_V: (L, C), h_E: (L, K, C), E_idx: (L, K)
        ref_h_V = TestUtils.lux_to_ref_nodes(h_V)
        ref_h_E = TestUtils.lux_to_ref_edges(h_E)
        ref_E_idx = E_idx[:, :, 1]' # (N, K)
        ref_mask_V = mask_V[:, 1]
        ref_mask_attend = mask_attend[:, :, 1]' # (N, K)
        
        ref_out = Ref.enc_layer_forward(ref_h_V, ref_h_E, ref_E_idx, ref_mask_V, ref_mask_attend, ref_layer; scale=30.0)
        
        # Compare
        diff_V = maximum(abs.(TestUtils.lux_to_ref_nodes(lux_V_out) .- ref_out.h_V))
        diff_E = maximum(abs.(TestUtils.lux_to_ref_edges(lux_E_out) .- ref_out.h_E))
        @info "Encoder Layer Max Diff" diff_V diff_E
        @test TestUtils.lux_to_ref_nodes(lux_V_out) ≈ ref_out.h_V atol=1e-3
        @test TestUtils.lux_to_ref_edges(lux_E_out) ≈ ref_out.h_E atol=1e-3
    end

    @testset "Decoder Layer Parity" begin
        layer = LuxProteinMPNN.DecoderLayer(node_dims, edge_dims)
        ps, st = Lux.setup(rng, layer)
        
        ref_dense = Ref.PositionWiseFFParams(
            randn(Float32, node_dims, node_dims * 4), randn(Float32, node_dims * 4),
            randn(Float32, node_dims * 4, node_dims), randn(Float32, node_dims)
        )
        ref_layer = Ref.DecLayerParams(
            randn(Float32, node_dims * 3 + edge_dims, node_dims), randn(Float32, node_dims),
            randn(Float32, node_dims, node_dims), randn(Float32, node_dims),
            randn(Float32, node_dims, node_dims), randn(Float32, node_dims),
            randn(Float32, node_dims), randn(Float32, node_dims),
            randn(Float32, node_dims), randn(Float32, node_dims),
            ref_dense
        )
        
        TestUtils.sync_dec!(ref_layer, ps)
        
        h_V = rand(Float32, node_dims, N, B)
        h_E = rand(Float32, edge_dims, K, N, B)
        h_S = rand(Float32, node_dims, N, B)
        E_idx = rand(1:N, K, N, B)
        mask_V = ones(Float32, N, B)
        mask_bw_fw = ones(Float32, K, N, B)
        
        (lux_V_out, _, _, _, _, _), _ = layer((h_V, h_E, h_S, E_idx, mask_V, mask_bw_fw), ps, st)
        
        ref_h_V = TestUtils.lux_to_ref_nodes(h_V)
        ref_h_E = TestUtils.lux_to_ref_edges(h_E)
        ref_mask_V = mask_V[:, 1]
        
        # Prepare "fat" edge for reference model to match 512-dim MLP
        # h_E (128) + h_S_neighbors (128) + h_V_neighbors (128) = 384
        h_V_neighbors = LuxProteinMPNN.gather_neighbors(h_V, E_idx)
        h_S_neighbors = LuxProteinMPNN.gather_neighbors(h_S, E_idx)
        ref_h_V_nb = TestUtils.lux_to_ref_edges(h_V_neighbors)
        ref_h_S_nb = TestUtils.lux_to_ref_edges(h_S_neighbors)
        ref_h_E_fat = cat(ref_h_E, ref_h_S_nb, ref_h_V_nb, dims=3)
        
        ref_out_h_V = Ref.dec_layer_forward(ref_h_V, ref_h_E_fat, ref_mask_V, ref_layer; scale=30.0)
        
        diff_V = maximum(abs.(TestUtils.lux_to_ref_nodes(lux_V_out) .- ref_out_h_V))
        @info "Decoder Layer Max Diff" diff_V
        @test TestUtils.lux_to_ref_nodes(lux_V_out) ≈ ref_out_h_V atol=1e-3
    end

    @testset "Advanced Inference Features" begin
        # Set up a small model instance for testing behavior
        model = LuxProteinMPNN.ProteinMPNN(node_dims, edge_dims; k_neighbors=K)
        ps, st = Lux.setup(rng, model)
        
        # Set up synthetic input
        X = randn(Float32, 3, 4, N, B)
        mask = ones(Float32, N, B)
        residue_idx = reshape(collect(1:N), N, B)
        chain_idx = ones(Int, N, B)
        S = rand(1:20, N, B) # Dummy WT sequence
        
        input = ProteinMPNNInput(X, mask, residue_idx, chain_idx, S)
        
        @testset "Constrained Sampling" begin
            # 1. Test omit_AA_mask (Omit amino acid 10 at all positions)
            omit_AA = zeros(Float32, 21, N, B)
            omit_AA[10, :, :] .= 1.0f0
            
            sampled_S, _ = sample(model, ps, st, input; omit_AA_mask=omit_AA)
            @test all(sampled_S .!= 10)
            
            # 2. Test chain_mask (Lock residues 2 and 4 to their wildtype identities)
            ch_mask = ones(Float32, N, B)
            ch_mask[2, 1] = 0.0f0
            ch_mask[4, 1] = 0.0f0
            
            sampled_S_lock, _ = sample(model, ps, st, input; chain_mask=ch_mask)
            @test sampled_S_lock[2, 1] == input.S[2, 1]
            @test sampled_S_lock[4, 1] == input.S[4, 1]
        end
        
        @testset "Symmetric Tied Sampling" begin
            # Establish ties: 1=3=5, and 2=4
            ties = [[1, 3, 5], [2, 4]]
            
            sampled_S_tied, _ = tied_sample(model, ps, st, input; tied_positions=ties)
            
            @test sampled_S_tied[1, 1] == sampled_S_tied[3, 1]
            @test sampled_S_tied[3, 1] == sampled_S_tied[5, 1]
            @test sampled_S_tied[2, 1] == sampled_S_tied[4, 1]
        end
        
        @testset "Analytical Probing APIs" begin
            # 1. Unconditional probs extraction
            unc_logits, _ = unconditional_probs(model, ps, st, input)
            @test size(unc_logits) == (21, N, B)
            
            # 2. Conditional probs extraction
            cond_logits, _ = conditional_probs(model, ps, st, input)
            @test size(cond_logits) == (21, N, B)
        end
    end

    @testset "Pre-trained Weight Loading" begin
        # 1. Verify lazy downloading resolution
        @testset "Download Checkpoint" begin
            local_path = download_checkpoint(:vanilla_48_020)
            @test isfile(local_path)
        end
        
        # 2. Verify high-level factory and structural mapping shape-conformity
        @testset "Preset Factory Init" begin
            model_w, ps_w, st_w = LuxProteinMPNN.ProteinMPNN(:vanilla_48_020; node_dims=128, edge_dims=128)
            
            @test model_w isa LuxProteinMPNN.ProteinMPNN
            @test model_w.k_neighbors == 48
            
            # Dry-run static setup to assert structure parity
            ref_ps, ref_st = Lux.setup(Random.default_rng(), model_w)
            
            # Enforce shape-conformity assertions
            @test size(ps_w.W_e.weight) == size(ref_ps.W_e.weight)
            @test size(ps_w.W_s.weight) == size(ref_ps.W_s.weight)
            @test size(ps_w.W_out.weight) == size(ref_ps.W_out.weight)
            
            @test size(ps_w.encoder.layer_1.message_mlp.layer_1.weight) == size(ref_ps.encoder.layer_1.message_mlp.layer_1.weight)
            @test size(ps_w.decoder.layer_3.ff_mlp.layer_2.bias) == size(ref_ps.decoder.layer_3.ff_mlp.layer_2.bias)
            
            @info "Validated shape-conformity on pretrained vanilla_48_020!"
        end
        
        # 3. Verify actual execution of forward inference passes using loaded weights
        @testset "Weighted Inference Functional Eval" begin
            model_w, ps_w, st_w = LuxProteinMPNN.ProteinMPNN(:vanilla_48_020; node_dims=128, edge_dims=128)
            
            # Use local test length N_test=60 to ensure enough neighbors exist for k_neighbors=48!
            N_test = 60 
            
            # Construct locally-scoped synthetic structural inputs for inference validation
            X = randn(Float32, 3, 4, N_test, B)
            mask = ones(Float32, N_test, B)
            residue_idx = reshape(collect(1:N_test), N_test, B)
            chain_idx = ones(Int, N_test, B)
            S = rand(1:20, N_test, B) # Provide synthetic wildtype sequence for scoring checks
            eval_input = LuxProteinMPNN.ProteinMPNNInput(X, mask, residue_idx, chain_idx, S)
            
            # Run full scoring forward pass
            scores, _ = score(model_w, ps_w, st_w, eval_input)
            @test size(scores) == (21, N_test, B)
            @test !any(isnan, scores)
            
            # Run autoregressive sampling pass
            S_sampled, _ = sample(model_w, ps_w, st_w, eval_input; temperature=0.1f0)
            @test size(S_sampled) == (N_test, B)
            @test all(1 .<= S_sampled .<= 21)
            
            @info "Successfully executed inference using pretrained vanilla_48_020!"
        end
    end
end



