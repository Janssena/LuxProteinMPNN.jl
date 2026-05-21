struct ProteinMPNNInput{T, TX<:AbstractArray{T, 4}, TM<:AbstractArray{Bool, 2}, TI<:AbstractArray{<:Integer, 2}, S<:Union{Nothing, AbstractArray{<:Integer, 2}}, TO<:AbstractMatrix{<:Integer}}
    X::TX
    mask::TM
    residue_idx::TI
    chain_idx::TI
    sequence::S
    decoding_order::TO
end

# Backward-compatible outer constructor
function ProteinMPNNInput(X, mask, residue_idx, chain_idx, sequence=nothing;
                          decoding_order=nothing, rng=Random.default_rng())
    N, B = size(mask)
    order = isnothing(decoding_order) ? _rand_decoder_order(rng, eltype(X), N, B) : decoding_order
    return ProteinMPNNInput(X, mask, residue_idx, chain_idx, sequence, order)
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
    W_s = Lux.Dense(21 => node_dims, use_bias=false)
    
    # Edge projection: Positional (66 dims) + RBF (16*25 dims)
    # Reference uses 16 RBFs and 25 atom pairs
    edge_proj = EdgeProjection(66, 16 * 25, edge_dims; hidden_dim=16)
    
    # Final edge projection after norm
    W_e = Lux.Dense(edge_dims => edge_dims)
    
    # Encoder
    enc_layers = [EncoderLayer(node_dims, edge_dims) for _ in 1:num_encoder_layers]
    encoder = Lux.Chain(enc_layers...)
    
    # Decoder
    dec_layers = [DecoderLayer(node_dims, edge_dims) for _ in 1:num_decoder_layers]
    decoder = Lux.Chain(dec_layers...)
    
    # Output projection
    W_out = Lux.Dense(node_dims => 21)
    
    return ProteinMPNN(W_s, edge_proj, W_e, encoder, decoder, W_out, k_neighbors)
end

function Lux.initialstates(rng::Random.AbstractRNG, l::ProteinMPNN)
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
    atoms = backbone_atoms_with_cb(input.X)
    
    # E_idx: (K, N, B) - Nearest neighbors based on CA distances
    E_idx = get_knn_indices(atoms.CA, input.mask, l.k_neighbors)
    
    # 2. RBF features for all 25 atom pairs
    # rbf_full: (16*25, K, N, B)
    rbf_full = coordinate_rbf_features(atoms, E_idx; D_count=16)
    
    # 3. Positional features
    # pos_onehot: (66, K, N, B)
    pos_onehot = get_positional_features(input.residue_idx, input.chain_idx, E_idx)
    
    # 4. Edge Projection
    h_E0, st_edge = l.edge_projection((; pos=pos_onehot, rbf=rbf_full), ps.edge_projection, st.edge_projection)
    h_E0, st_we = l.W_e(h_E0, ps.W_e, st.W_e)
    
    # 5. Encoder
    mask_attend = get_mask_attend(input.mask, E_idx)
    C_node = size(ps.W_s.weight, 1)
    h_V0 = zeros(eltype(h_E0), C_node, size(h_E0, 3), size(h_E0, 4))
    
    (h_V_enc, h_E_enc, _, _, _), st_enc = l.encoder(
        (; node=h_V0, edge=h_E0, neighbor_idxs=E_idx, node_mask=input.mask, attn_mask=mask_attend),
        ps.encoder, st.encoder
    )
    
    # 6. Decoder (Scoring or Sampling)
    if input.sequence !== nothing
        # Score mode (Sequence is provided)
        # Direct embedding lookup — avoids OneHotArray × Float32 slow matmul
        h_S = ps.W_s.weight[:, vec(input.sequence)]
        h_S = reshape(h_S, size(ps.W_s.weight, 1), size(input.sequence)...)
        st_s = st.W_s
        
        # Causal mask for autoregressive decoding
        decoding_order = input.decoding_order
        N_nodes, B_batch = size(input.mask)
        
        # Vectorized inverse perm to map center and neighbor nodes to visiting sequence ranks
        order_rank = zeros(Int, N_nodes, B_batch)
        for b in 1:B_batch
            order_rank[decoding_order[:, b], b] .= 1:N_nodes
        end
        neighbor_rank = dropdims(gather_neighbors(reshape(order_rank, 1, N_nodes, B_batch), E_idx), dims=1)
        
        # Neighbor is visible (mask_bw = 1) if its sequence rank is strictly less than center rank
        mask_bw = neighbor_rank .< reshape(order_rank, 1, N_nodes, B_batch)
        # Saturate by mask attention to nullify padded coordinates
        mask_bw = mask_bw .& mask_attend
        
        # h_V for decoder starts as h_V_enc, and static h_V_enc is passed at the end to preserve initial node features for gating
        (h_V_dec, _, _, _, _, _, _), st_dec = l.decoder(
            (; node=h_V_enc, edge=h_E_enc, seq=h_S, neighbor_idxs=E_idx, node_mask=input.mask, causal_mask=mask_bw, enc_node=h_V_enc),
            ps.decoder, st.decoder
        )
        
        logits, st_out = l.W_out(h_V_dec, ps.W_out, st.W_out)
        
        return logits, (edge_projection=st_edge, W_e=st_we, encoder=st_enc, W_s=st_s, decoder=st_dec, W_out=st_out)
    else
        # Sample mode (Placeholder - implementation in inference.jl)
        return nothing, st
    end
end

# --- Internal Utility Functions ---

"""
    _rand_decoder_order(rng, ::Type{T}, N::Int, B::Int)

Generate a random autoregressive decoding order by sampling Gaussian noise
and sorting by absolute value per batch.
"""
function _rand_decoder_order(rng::Random.AbstractRNG, ::Type{T}, N::Int, B::Int) where {T}
    noise = randn(rng, T, N, B)
    order = zeros(Int, N, B)
    for b in 1:B
        order[:, b] .= sortperm(abs.(noise[:, b]))
    end
    return order
end

"""
    randomize_decoder_order!(rng::AbstractRNG, input::ProteinMPNNInput)

Regenerate the decoding order in-place using a new random seed.
"""
function randomize_decoder_order!(rng::Random.AbstractRNG, input::ProteinMPNNInput)
    N, B = size(input.mask)
    input.decoding_order .= _rand_decoder_order(rng, eltype(input.mask), N, B)
    return input
end


function get_positional_features(residue_idx, chain_idx, E_idx)
    # residue_idx: (N, B), chain_idx: (N, B), E_idx: (K, N, B)
    N, B = size(residue_idx)
    
    # Vectorized gather for residue and chain indices at neighbor positions
    # res_neighbors: (1, K, N, B)
    res_neighbors = gather_neighbors(reshape(residue_idx, 1, N, B), E_idx)
    chain_neighbors_gathered = gather_neighbors(reshape(chain_idx, 1, N, B), E_idx)
    
    # Compute relative offsets and chain mask
    offset = reshape(residue_idx, 1, N, B) .- dropdims(res_neighbors, dims=1)
    chain_mask = dropdims(chain_neighbors_gathered, dims=1) .== reshape(chain_idx, 1, N, B)
    
    buckets = positional_buckets(offset, Int.(chain_mask))
    return positional_onehot(buckets)
end

function get_mask_attend(mask, E_idx)
    return mask_attend_from_mask(mask, E_idx)
end
