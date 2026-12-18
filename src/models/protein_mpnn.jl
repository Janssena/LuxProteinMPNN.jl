struct ProteinMPNNInput{T, TX<:AbstractArray{T, 4}, TM<:AbstractArray{Bool, 2}, TI<:AbstractArray{<:Integer, 2}, S<:Union{Nothing, AbstractArray{<:Integer, 2}}, TO<:AbstractMatrix{<:Integer}}
    X::TX
    mask::TM
    residue_idx::TI
    chain_idx::TI
    sequence::S
    decoding_order::TO
end

"""
    ProteinMPNNInput(X, mask, residue_idx, chain_idx, sequence=nothing;
                     decoding_order=nothing, chain_mask=nothing, rng=Random.default_rng())

Pass a Boolean `chain_mask` to prioritize fixed positions (`false`) when generating the
order. As in ProteinMPNN, absolute Gaussian noise is weighted by `0.0001` for fixed or
masked positions and `1.0001` otherwise. An explicit `decoding_order` takes precedence.
Pass the mask to [`sample`](@ref) as well to keep the fixed identities from `sequence`.
"""
function ProteinMPNNInput(X, mask, residue_idx, chain_idx, sequence=nothing;
                          decoding_order=nothing, chain_mask=nothing, rng=Random.default_rng())
    N, B = size(mask)
    if isnothing(decoding_order)
        design = nothing
        if !isnothing(chain_mask)
            chain_mask isa AbstractMatrix{Bool} || throw(ArgumentError("chain_mask must be a Boolean matrix"))
            size(chain_mask) == (N, B) || throw(DimensionMismatch("chain_mask must have size ($N, $B)"))
            cpu = Lux.cpu_device()  # order is generated on the host
            design = cpu(mask) .& cpu(chain_mask)
        end
        decoding_order = _rand_decoder_order(rng, eltype(X), N, B; design)
    end
    return ProteinMPNNInput(X, mask, residue_idx, chain_idx, sequence, decoding_order)
end

# Move an entire input to another backend in one call: `gpu_device()(input)` or
# `Adapt.adapt(backend, input)`. Each field is adapted, so all downstream code sees device arrays.
Adapt.@adapt_structure ProteinMPNNInput

# `ca_only` (a `StaticBool`, `True`/`False`) selects the edge-feature pipeline — a property of the
# checkpoint, not a runtime input. It is dispatched on (not branched), so the forward stays
# branch-free while the choice is a plain, inspectable struct field.
struct ProteinMPNN{W, E, WE, EN, DE, O, CA<:StaticBool} <: Lux.AbstractLuxContainerLayer{(:W_s, :edge_projection, :W_e, :encoder, :decoder, :W_out)}
    W_s::W # Embedding for S
    edge_projection::E
    W_e::WE # Final edge projection
    encoder::EN
    decoder::DE
    W_out::O
    k_neighbors::Int
    ca_only::CA
end

function ProteinMPNN(node_dims::Int, edge_dims::Int;
                     num_encoder_layers::Int=3,
                     num_decoder_layers::Int=3,
                     k_neighbors::Int=30,
                     ca_only::Bool=false)

    # Token embedding for amino acids (21 classes)
    W_s = Lux.Dense(21 => node_dims, use_bias=false)

    # Edge projection input (besides the shared positional 66→16): the backbone model uses 25
    # atom-pair RBFs (16*25=400); the Cα-only model uses 9 Cα-pair RBFs + 7 orientation dims (151).
    rbf_dims = ca_only ? (16 * 9 + 7) : (16 * 25)
    edge_proj = EdgeProjection(66, rbf_dims, edge_dims; hidden_dim=16)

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

    return ProteinMPNN(W_s, edge_proj, W_e, encoder, decoder, W_out, k_neighbors, static(ca_only))
end

# Edge-feature inputs to `EdgeProjection`: shared positional features + a mode-specific RBF block.
# Dispatched on the `ca_only` StaticBool so the forward carries no `ca_only` branch.
_rbf_block(::False, input, E_idx) =
    coordinate_rbf_features(backbone_atoms_with_cb(input.X), E_idx; D_count=16)   # backbone: 25-pair RBF
_rbf_block(::True, input, E_idx) =
    ca_coordinate_features(input.X[:, 2, :, :], E_idx)   # Cα-only: atom index 2 of (N, Cα, C, O)

_edge_inputs(l::ProteinMPNN, input, E_idx) = (;
    pos = get_positional_features(input.residue_idx, input.chain_idx, E_idx),
    rbf = _rbf_block(l.ca_only, input, E_idx))

function Lux.initialstates(rng::Random.AbstractRNG, l::ProteinMPNN)
    return (
        W_s = Lux.initialstates(rng, l.W_s),
        edge_projection = Lux.initialstates(rng, l.edge_projection),
        W_e = Lux.initialstates(rng, l.W_e),
        encoder = Lux.initialstates(rng, l.encoder),
        decoder = Lux.initialstates(rng, l.decoder),
        W_out = Lux.initialstates(rng, l.W_out),
        # Input-derived buffers, populated by `update_state` (or auto-filled on first call):
        E_idx = nothing,       # k-NN neighbour indices (K, N, B)
        order_rank = nothing,  # decoding-order rank per node (N, B)
        epsilon = nothing,     # Gumbel noise for sampling (21, N, B)
    )
end

# Scoring forward pass. Input-derived buffers (k-NN indices, decoding ranks) come from the
# completed state; `_ensure_state` fills them on first use. Sampling lives in `sample`.
function (l::ProteinMPNN)(input::ProteinMPNNInput, ps, st)
    st = _ensure_state(l, st, input)
    E_idx = st.E_idx

    # Features → edge embedding (feature pipeline dispatched on the model's `ca_only` StaticBool).
    h_E0, st_edge = l.edge_projection(_edge_inputs(l, input, E_idx), ps.edge_projection, st.edge_projection)
    h_E0, st_we = l.W_e(h_E0, ps.W_e, st.W_e)

    # Encoder
    mask_attend = get_mask_attend(input.mask, E_idx)
    C_node = size(ps.W_s.weight, 1)
    h_V0 = _zeros_like(h_E0, eltype(h_E0), C_node, size(h_E0, 3), size(h_E0, 4))
    (h_V_enc, h_E_enc, _, _, _), st_enc = l.encoder(
        (; node=h_V0, edge=h_E0, neighbor_idxs=E_idx, node_mask=input.mask, attn_mask=mask_attend),
        ps.encoder, st.encoder
    )

    # Decoder (parallel, causal): sequence embeddings + static causal mask from decoding ranks.
    h_S = _seq_embedding(ps.W_s.weight, input.sequence)
    mask_bw = _causal_mask(st.order_rank, E_idx, mask_attend)
    (h_V_dec, _, _, _, _, _, _), st_dec = l.decoder(
        (; node=h_V_enc, edge=h_E_enc, seq=h_S, neighbor_idxs=E_idx, node_mask=input.mask, causal_mask=mask_bw, enc_node=h_V_enc),
        ps.decoder, st.decoder
    )

    logits, st_out = l.W_out(h_V_dec, ps.W_out, st.W_out)

    new_st = merge(st, (edge_projection=st_edge, W_e=st_we, encoder=st_enc, W_s=st.W_s, decoder=st_dec, W_out=st_out))
    return logits, new_st
end

# --- Internal Utility Functions ---

"""
    _rand_decoder_order(rng, ::Type{T}, N::Int, B::Int; design=nothing)

Sort absolute Gaussian noise per batch, optionally weighted by the design mask.
"""
function _rand_decoder_order(rng::Random.AbstractRNG, ::Type{T}, N::Int, B::Int; design=nothing) where {T}
    noise = randn(rng, T, N, B)
    order = zeros(Int, N, B)
    for b in 1:B
        z = view(noise, :, b)
        priority = isnothing(design) ? abs.(z) : (view(design, :, b) .+ 1f-4) .* abs.(z)
        sortperm!(view(order, :, b), priority)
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
