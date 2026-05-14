#!/usr/bin/env julia

using LuxProteinMPNN
using Lux
using Random
using Statistics
using BenchmarkTools

using NPZ

# Load Reference implementation
include("../reference/ProteinMPNN.jl/src/ProteinMPNN.jl")
import .ProteinMPNN as RefModule

println("Loading Reference model...")
ref_model = RefModule.mk_mpnn_model()

# Get dimensions from ref
node_dims = size(ref_model.params.W_s, 2)
edge_dims = size(ref_model.params.W_e_w, 2)
println("Model dimensions: node_dims=$node_dims, edge_dims=$edge_dims")

# Load Test Utils (needed for sync and conversion)
include("../test/test_utils.jl")
using .TestUtils

function load_fixture(fixture_path)
    data = npzread(fixture_path)
    # Convert NPZ data to ProteinMPNNInput
    # Reference NPZ format: X: (L, 4, 3), mask: (L,), residue_idx: (L,), chain_idx: (L,), S: (L,)
    X = permutedims(Float32.(data["X"]), (3, 2, 1)) # (3, 4, L)
    X = reshape(X, 3, 4, size(X, 3), 1) # (3, 4, L, 1)
    
    mask = Float32.(data["mask"])
    mask = reshape(mask, size(mask, 1), 1) # (L, 1)
    
    residue_idx = Int.(data["residue_idx"])
    residue_idx = reshape(residue_idx, size(residue_idx, 1), 1) # (L, 1)
    
    chain_idx = Int.(data["chain_idx"])
    chain_idx = reshape(chain_idx, size(chain_idx, 1), 1) # (L, 1)
    
    S = Int.(data["S"])
    S = reshape(S, size(S, 1), 1) # (L, 1)
    
    return ProteinMPNNInput(X, mask, residue_idx, chain_idx, S)
end

function run_benchmarks()
    println("=== LuxProteinMPNN Benchmark ===")
    
    fixture_path = joinpath(@__DIR__, "..", "reference", "ProteinMPNN.jl", "reference", "baselines", "1O91_chainA_seed0_batch2_temp0p1.npz")
    
    if isfile(fixture_path)
        println("Loading fixture: ", basename(fixture_path))
        input = load_fixture(fixture_path)
    else
        println("Fixture not found, using dummy data.")
        N, B = 100, 1
        X = randn(Float32, 3, 4, N, B)
        mask = ones(Float32, N, B)
        residue_idx = reshape(collect(1:N), N, B)
        chain_idx = ones(Int, N, B)
        S = ones(Int, N, B)
        input = ProteinMPNNInput(X, mask, residue_idx, chain_idx, S)
    end
    
    model = LuxProteinMPNN.ProteinMPNN(node_dims, edge_dims)
    rng = Random.default_rng()
    ps, st = Lux.setup(rng, model)
    
    println("\nBenchmarking Forward Pass (Scoring)...")
    # Warmup
    score(model, ps, st, input)
    print("Lux Forward: ")
    @time score(model, ps, st, input)
    
    println("\nBenchmarking Feature Extraction...")
    # Setup Ref params for features
    ref_params = TestUtils.sync_model!(ref_model.params, ps)
    
    # Lux Features
    print("Lux Features:        ")
    @time feats = LuxProteinMPNN.protein_mpnn_features(input)
    
    # Ref Features
    ref_X = TestUtils.lux_to_ref_coords(input.X)
    ref_mask = input.mask[:, 1]
    ref_residue_idx = input.residue_idx[:, 1]
    ref_chain_idx = input.chain_idx[:, 1]
    
    print("Ref Features:        ")
    @time begin
        raw = RefModule.raw_edge_features(ref_X, ref_mask, ref_residue_idx, ref_chain_idx; top_k=ref_params.k_neighbors, num_rbf=16)
        RefModule.project_edge_embeddings(raw.positional_onehot, raw.rbf_all, ref_params.edge_projection; eps=1e-5)
    end
    
    println("\nBenchmarking Encoder Stack...")
    # Prepare Encoder Inputs
    pos_onehot = LuxProteinMPNN.get_positional_features(input.residue_idx, input.chain_idx, feats.E_idx)
    h_E0, _ = model.edge_projection((pos_onehot, feats.rbf_full), ps.edge_projection, st.edge_projection)
    h_E0, _ = model.W_e(h_E0, ps.W_e, st.W_e)
    h_V0 = zeros(Float32, node_dims, size(input.X, 3), size(input.X, 4))
    mask_attend = LuxProteinMPNN.get_mask_attend(input.mask, feats.E_idx)
    
    # Lux Encoder
    print("Lux Encoder Stack:   ")
    @time model.encoder((h_V0, h_E0, feats.E_idx, input.mask, mask_attend), ps.encoder, st.encoder)
    
    # Ref Encoder
    ref_h_V = TestUtils.lux_to_ref_nodes(h_V0)
    ref_h_E = TestUtils.lux_to_ref_edges(h_E0)
    ref_E_idx = feats.E_idx[:, :, 1]'
    ref_mask_V = input.mask[:, 1]
    ref_mask_attend = mask_attend[:, :, 1]'
    
    print("Ref Encoder Stack:   ")
    @time RefModule.encoder_stack_forward(ref_h_V, ref_h_E, ref_E_idx, ref_mask_V, ref_mask_attend, ref_params.enc_layers; scale=30.0)
    
    println("\nBenchmarking Decoder Stack (Single Step)...")
    # Setup Decoder Inputs
    h_S = randn(Float32, node_dims, size(input.X, 3), size(input.X, 4))
    h_E_enc = randn(Float32, edge_dims, size(feats.E_idx, 1), size(input.X, 3), size(input.X, 4))
    mask_bw = ones(Float32, size(feats.E_idx, 1), size(input.X, 3), size(input.X, 4))
    
    # Lux Decoder
    print("Lux Decoder Stack:   ")
    @time model.decoder((h_V0, h_E_enc, h_S, feats.E_idx, input.mask, mask_bw), ps.decoder, st.decoder)
    
    # Ref Decoder
    ref_h_S = TestUtils.lux_to_ref_nodes(h_S)
    ref_h_E_enc = TestUtils.lux_to_ref_edges(h_E_enc)
    
    # We need to match the 512 input dimension for Ref decoder
    # h_ES = [h_E, h_S_neighbor] (128+128 = 256)
    ref_h_ES = RefModule.cat_neighbors_nodes(zeros(Float32, size(ref_h_S)), ref_h_E_enc, ref_E_idx)
    # h_ESV = [h_V, h_ES, h_V_neighbor]? No, Ref cat_neighbors_nodes is [h_neighbors, h_nodes[E_idx]]
    # Let's just follow _decoder_conditional_forward exactly
    ref_h_ES_real = RefModule.cat_neighbors_nodes(ref_h_S, ref_h_E_enc, ref_E_idx)
    ref_h_ESV = RefModule.cat_neighbors_nodes(ref_h_V, ref_h_ES_real, ref_E_idx)
    
    print("Ref Decoder Layer:   ")
    @time RefModule.dec_layer_forward(ref_h_V, ref_h_ESV, ref_mask_V, ref_params.dec_layers[1])
    
    println("\nBenchmarking Full Sampling (Autoregressive)...")
    # Warmup
    sample(model, ps, st, input; temperature=0.1f0)
    
    # Lux Sample
    print("Lux Sample (O(N)):    ")
    @time sample(model, ps, st, input; temperature=0.1f0)
    
    # Ref Sample
    print("Ref Sample (O(N^2)):  ")
    @time RefModule.sample_with_gumbel(
        ref_params,
        ref_X,
        ref_mask,
        ref_residue_idx,
        ref_chain_idx;
        decoding_order=collect(1:size(input.X, 3)),
        temperature=0.1f0,
        rng=rng
    )
    
    println("\n\nDone.")
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_benchmarks()
end
