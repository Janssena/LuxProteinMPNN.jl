module ProteinMPNNModel

using Lux
using Random
using ..NNOps
using ..Features
using ..Blocks
using ..Alphabet
using ..Encoder
using ..Decoder

export ProteinMPNN, ProteinMPNNInput

struct ProteinMPNNInput{T, TX<:AbstractArray{T, 4}, TM<:AbstractArray{T, 2}, TI<:AbstractArray{<:Integer, 2}}
    X::TX
    mask::TM
    residue_idx::TI
    chain_idx::TI
    S::Union{Nothing, TI}
end

struct ProteinMPNN{W, E, WE, EN, DE, O} <: Lux.AbstractLuxContainerLayer{(:W_s, :edge_projection, :W_e, :encoder, :decoder, :W_out)}
    W_s::W # Embedding for S
    edge_projection::E
    W_e::WE # Final edge projection
    encoder::EN
    decoder::DE
    W_out::O
    k_neighbors::Int
end

function ProteinMPNN(node_dims::Int, edge_dims::Int; 
                     num_encoder_layers::Int=3, 
                     num_decoder_layers::Int=3,
                     k_neighbors::Int=30)
    
    # Token embedding for amino acids (21 classes)
    W_s = Dense(21 => node_dims, use_bias=false)
    
    # Edge projection: Positional (66 dims) + RBF (16*25 dims)
    # Reference uses 16 RBFs and 25 atom pairs
    edge_proj = EdgeProjection(66, 16 * 25, edge_dims; hidden_dim=16)
    
    # Final edge projection after norm
    W_e = Dense(edge_dims => edge_dims)
    
    # Encoder
    enc_layers = [EncoderLayer(node_dims, edge_dims) for _ in 1:num_encoder_layers]
    encoder = Chain(enc_layers...)
    
    # Decoder
    dec_layers = [DecoderLayer(node_dims, edge_dims) for _ in 1:num_decoder_layers]
    decoder = Chain(dec_layers...)
    
    # Output projection
    W_out = Dense(node_dims => 21)
    
    return ProteinMPNN(W_s, edge_proj, W_e, encoder, decoder, W_out, k_neighbors)
end

function Lux.initialstates(rng::AbstractRNG, l::ProteinMPNN)
    return (
        W_s = Lux.initialstates(rng, l.W_s),
        edge_projection = Lux.initialstates(rng, l.edge_projection),
        W_e = Lux.initialstates(rng, l.W_e),
        encoder = Lux.initialstates(rng, l.encoder),
        decoder = Lux.initialstates(rng, l.decoder),
        W_out = Lux.initialstates(rng, l.W_out),
        epsilon = nothing # Placeholder for noise buffer
    )
end

function (l::ProteinMPNN)(input::ProteinMPNNInput, ps, st)
    # 1. Feature Extraction
    # Coordinates: (3, 4, N, B) -> atoms: (N, CA, C, O, CB)
    atoms = Features.backbone_atoms_with_cb(input.X)
    
    # E_idx: (K, N, B) - Nearest neighbors based on CA distances
    E_idx = NNOps.get_knn_indices(atoms.CA, input.mask, l.k_neighbors)
    
    # 2. RBF features for all 25 atom pairs
    # rbf_full: (16*25, K, N, B)
    rbf_full = Features.coordinate_rbf_features(atoms, E_idx; D_count=16)
    
    # 3. Positional features
    # pos_onehot: (66, K, N, B)
    pos_onehot = get_positional_features(input.residue_idx, input.chain_idx, E_idx)
    
    # 4. Edge Projection
    e_emb, st_edge = l.edge_projection((pos_onehot, rbf_full), ps.edge_projection, st.edge_projection)
    h_E0, st_we = l.W_e(e_emb, ps.W_e, st.W_e)
    
    # 5. Encoder
    mask_attend = get_mask_attend(input.mask, E_idx)
    C_node = size(ps.W_s.weight, 1)
    h_V0 = zeros(eltype(h_E0), C_node, size(h_E0, 3), size(h_E0, 4))
    
    (h_V_enc, h_E_enc, _, _, _), st_enc = l.encoder((h_V0, h_E0, E_idx, input.mask, mask_attend), ps.encoder, st.encoder)
    
    # 6. Decoder (Scoring or Sampling)
    if input.S !== nothing
        # Score mode (Sequence is provided)
        # S_onehot: OneHotArray(21, N, B)
        S_onehot = Alphabet.one_hot_aa(input.S, 21)
        h_S, st_s = l.W_s(S_onehot, ps.W_s, st.W_s)
        
        # Causal mask for autoregressive decoding
        mask_bw = mask_attend # Simplified
        
        # h_V for decoder starts as h_V_enc
        (h_V_dec, _, _, _, _, _), st_dec = l.decoder((h_V_enc, h_E_enc, h_S, E_idx, input.mask, mask_bw), ps.decoder, st.decoder)
        
        logits, st_out = l.W_out(h_V_dec, ps.W_out, st.W_out)
        
        return logits, (edge_projection=st_edge, W_e=st_we, encoder=st_enc, W_s=st_s, decoder=st_dec, W_out=st_out)
    else
        # Sample mode (Placeholder - implementation in inference.jl)
        return nothing, st
    end
end

# --- Internal Utility Functions ---


function get_positional_features(residue_idx, chain_idx, E_idx)
    # residue_idx: (N, B), chain_idx: (N, B), E_idx: (K, N, B)
    N, B = size(residue_idx)
    
    # Vectorized gather for residue and chain indices at neighbor positions
    # res_neighbors: (1, K, N, B)
    res_neighbors = NNOps.gather_neighbors(reshape(residue_idx, 1, N, B), E_idx)
    chain_neighbors_gathered = NNOps.gather_neighbors(reshape(chain_idx, 1, N, B), E_idx)
    
    # Compute relative offsets and chain mask
    offset = dropdims(res_neighbors, dims=1) .- reshape(residue_idx, 1, N, B)
    chain_mask = dropdims(chain_neighbors_gathered, dims=1) .== reshape(chain_idx, 1, N, B)
    
    buckets = Features.positional_buckets(offset, Int.(chain_mask))
    return Features.positional_onehot(buckets)
end

function get_mask_attend(mask, E_idx)
    return Features.mask_attend_from_mask(mask, E_idx)
end


end # module
