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
        lux_rbf = LuxProteinMPNN.Features.rbf_encode(D)
        
        # Ref wants (L, K, C) but rbf_encode in ref takes (D) and returns (..., dc)
        # So it's (K, N, dc) or (L, K, dc)
        ref_D = D[:, :, 1] # (K, N)
        ref_rbf = Ref.rbf_encode(ref_D) # (K, N, 16)
        
        @test size(lux_rbf) == (16, K, N, 1)
        @test collect(permutedims(lux_rbf[:, :, :, 1], (2, 3, 1))) ≈ ref_rbf
        
        # 2. Positional Buckets
        offset = rand(-50:50, K, N, B)
        chain = rand(0:1, K, N, B)
        lux_buckets = LuxProteinMPNN.Features.positional_buckets(offset, chain)
        ref_buckets = Ref.positional_buckets(offset[:, :, 1], chain[:, :, 1])
        @test lux_buckets[:, :, 1] == ref_buckets
        
        # 3. Positional One-hot
        lux_pos_oh = LuxProteinMPNN.Features.positional_onehot(lux_buckets)
        ref_pos_oh = Ref.positional_onehot(ref_buckets)
        @test collect(permutedims(lux_pos_oh[:, :, :, 1], (2, 3, 1))) == ref_pos_oh
    end

    @testset "Edge Projection Parity" begin
        # Token embedding dims in Ref: positional (66), rbf (400 -> 16*25)
        pos_dim = 66
        rbf_dim = 400
        out_dim = edge_dims
        
        layer = LuxProteinMPNN.Blocks.EdgeProjection(pos_dim, rbf_dim, out_dim)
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
        layer = LuxProteinMPNN.Encoder.EncoderLayer(node_dims, edge_dims)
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
        layer = LuxProteinMPNN.Decoder.DecoderLayer(node_dims, edge_dims)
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
        h_V_neighbors = LuxProteinMPNN.NNOps.gather_neighbors(h_V, E_idx)
        h_S_neighbors = LuxProteinMPNN.NNOps.gather_neighbors(h_S, E_idx)
        ref_h_V_nb = TestUtils.lux_to_ref_edges(h_V_neighbors)
        ref_h_S_nb = TestUtils.lux_to_ref_edges(h_S_neighbors)
        ref_h_E_fat = cat(ref_h_E, ref_h_S_nb, ref_h_V_nb, dims=3)
        
        ref_out_h_V = Ref.dec_layer_forward(ref_h_V, ref_h_E_fat, ref_mask_V, ref_layer; scale=30.0)
        
        diff_V = maximum(abs.(TestUtils.lux_to_ref_nodes(lux_V_out) .- ref_out_h_V))
        @info "Decoder Layer Max Diff" diff_V
        @test TestUtils.lux_to_ref_nodes(lux_V_out) ≈ ref_out_h_V atol=1e-3
    end
end
