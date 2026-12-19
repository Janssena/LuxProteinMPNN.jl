"""
    EncoderLayer(node_dims::Int, edge_dims::Int; hidden_dims::Int=node_dims*4, scale::Real=30, gelu=Lux.gelu)
    EncoderLayer(dims::Pair{Int,Int}; hidden_dims::Int=first(dims)*4, scale::Real=30, gelu=Lux.gelu)

Encoder layer for ProteinMPNN. Performs message passing over node and edge features.
"""
struct EncoderLayer{M1, M2, F, N1<:Lux.LayerNorm, N2<:Lux.LayerNorm, N3<:Lux.LayerNorm, S} <: Lux.AbstractLuxContainerLayer{(:message_mlp, :edge_mlp, :ff_mlp, :norm1, :norm2, :norm3)}
    message_mlp::M1
    edge_mlp::M2
    ff_mlp::F
    norm1::N1
    norm2::N2
    norm3::N3
    scale::S
end

function EncoderLayer(node_dims::Int, edge_dims::Int; hidden_dims::Int=node_dims*4, scale::Real=30, gelu=Lux.gelu)
    # Message MLP input: node_dims (center) + edge_dims + node_dims (neighbor)
    m_mlp = MessageMLP(node_dims * 2 + edge_dims, node_dims; gelu)
    e_mlp = MessageMLP(node_dims * 2 + edge_dims, edge_dims; gelu)
    ff = PositionWiseFF(node_dims, node_dims; hidden_dims, gelu)

    return EncoderLayer(
        m_mlp, e_mlp, ff,
        Lux.LayerNorm((node_dims, 1); dims=1),
        Lux.LayerNorm((node_dims, 1); dims=1),
        Lux.LayerNorm((edge_dims, 1, 1); dims=1),
        scale
    )
end

EncoderLayer(dims::Pair{Int,Int}; hidden_dims::Int=first(dims)*4, scale::Real=30, gelu=Lux.gelu) =
    EncoderLayer(first(dims), last(dims); hidden_dims, scale, gelu)

function Lux.initialstates(rng::Random.AbstractRNG, l::EncoderLayer)
    return (
        message_mlp = Lux.initialstates(rng, l.message_mlp),
        edge_mlp = Lux.initialstates(rng, l.edge_mlp),
        ff_mlp = Lux.initialstates(rng, l.ff_mlp),
        norm1 = Lux.initialstates(rng, l.norm1),
        norm2 = Lux.initialstates(rng, l.norm2),
        norm3 = Lux.initialstates(rng, l.norm3),
        scale = l.scale
    )
end

"""
    _encoder_message(h_V, h_E, E_idx)

Construct the encoder message input by concatenating, along the feature dimension,
`[h_V_center (C); h_E (Ce); h_V_neighbor (C)]` → `(2C + Ce, K, N, B)`.

The generic method is written entirely with array operations (`repeat`, gather via fancy
indexing, `cat`) so it runs on any backend — CPU or GPU — without scalar indexing. A CPU-only
method (`Array` inputs) uses a single fused loop to avoid the three temporaries.
"""
function _encoder_message(h_V::AbstractArray{T, 3}, h_E::AbstractArray{T, 4},
                          E_idx::AbstractArray{<:Integer, 3}) where T
    h_V_center = repeat_node_features(h_V, size(E_idx, 1))
    h_V_neighbors = gather_neighbors(h_V, E_idx)
    return cat(h_V_center, h_E, h_V_neighbors, dims=1)
end

function _encoder_message(h_V::Array{T, 3}, h_E::Array{T, 4},
                          E_idx::AbstractArray{<:Integer, 3}) where T
    C, N, B = size(h_V)
    K = size(E_idx, 1)
    Ce = size(h_E, 1)
    Co = C + Ce + C
    out = Array{T}(undef, Co, K, N, B)
    @inbounds for b in 1:B, n in 1:N, k in 1:K
        nbr = E_idx[k, n, b]
        for c in 1:C
            out[c, k, n, b] = h_V[c, n, b]
            out[C + Ce + c, k, n, b] = h_V[c, nbr, b]
        end
        for c in 1:Ce
            out[C + c, k, n, b] = h_E[c, k, n, b]
        end
    end
    return out
end


# Old forward (kept for reference / benchmarking)
function encoder_forward_old(l::EncoderLayer, inputs::Tuple, ps, st)
    h_V, h_E, E_idx, mask_V, mask_attend = inputs

    h_V_center = repeat_node_features(h_V, size(E_idx, 1))
    h_V_neighbors = gather_neighbors(h_V, E_idx)

    h_EV = cat(h_V_center, h_E, h_V_neighbors, dims=1)

    h_message, st_m = l.message_mlp(h_EV, ps.message_mlp, st.message_mlp)

    ma = reshape(mask_attend, 1, size(mask_attend)...)
    h_message = h_message .* ma

    dh = dropdims(sum(h_message, dims=2), dims=2) ./ st.scale

    h_V1, st_n1 = l.norm1(h_V .+ dh, ps.norm1, st.norm1)

    dh2, st_f = l.ff_mlp(h_V1, ps.ff_mlp, st.ff_mlp)
    h_V2, st_n2 = l.norm2(h_V1 .+ dh2, ps.norm2, st.norm2)

    mv = reshape(mask_V, 1, size(mask_V)...)
    h_V2 = h_V2 .* mv

    h_V2_center = repeat_node_features(h_V2, size(E_idx, 1))
    h_V2_neighbors = gather_neighbors(h_V2, E_idx)
    h_EV2 = cat(h_V2_center, h_E, h_V2_neighbors, dims=1)

    h_message_e, st_e = l.edge_mlp(h_EV2, ps.edge_mlp, st.edge_mlp)
    h_E2, st_n3 = l.norm3(h_E .+ h_message_e, ps.norm3, st.norm3)

    new_st = (
        message_mlp = st_m, edge_mlp = st_e, ff_mlp = st_f,
        norm1 = st_n1, norm2 = st_n2, norm3 = st_n3,
        scale = st.scale
    )

    return (h_V2, h_E2, E_idx, mask_V, mask_attend), new_st
end

# Core: positional args, returns NamedTuple
function (l::EncoderLayer)(node::AbstractArray{T}, edge, neighbor_idxs, node_mask, attn_mask, ps, st) where T
    h_EV = _encoder_message(node, edge, neighbor_idxs)

    h_message, st_m = l.message_mlp(h_EV, ps.message_mlp, st.message_mlp)

    # Zero out messages from masked (padding) neighbors before summing (matches the
    # PyTorch reference `h_message = mask_attend * h_message`).
    _apply_message_mask!(h_message, attn_mask)

    dh = dropdims(sum(h_message, dims=2), dims=2) ./ T(st.scale) # TODO: the state should already have the correct type...

    h_V1, st_n1 = l.norm1(node .+ dh, ps.norm1, st.norm1)

    dh2, st_f = l.ff_mlp(h_V1, ps.ff_mlp, st.ff_mlp)
    h_V2, st_n2 = l.norm2(h_V1 .+ dh2, ps.norm2, st.norm2)

    # Zero out padded node outputs (matches the PyTorch reference `h_V = mask_V * h_V`).
    _apply_node_mask!(h_V2, node_mask)

    h_EV2 = _encoder_message(h_V2, edge, neighbor_idxs)

    h_message_e, st_e = l.edge_mlp(h_EV2, ps.edge_mlp, st.edge_mlp)
    h_E2, st_n3 = l.norm3(edge .+ h_message_e, ps.norm3, st.norm3)

    new_st = (
        message_mlp = st_m, edge_mlp = st_e, ff_mlp = st_f,
        norm1 = st_n1, norm2 = st_n2, norm3 = st_n3,
        scale = st.scale
    )

    return (; node=h_V2, edge=h_E2, neighbor_idxs, node_mask, attn_mask), new_st
end

# NamedTuple wrapper
(l::EncoderLayer)(inputs::NamedTuple, ps, st) = l(
    inputs.node,
    inputs.edge,
    inputs.neighbor_idxs,
    get(inputs, :node_mask, nothing),
    get(inputs, :attn_mask, nothing),
    ps, st
)
