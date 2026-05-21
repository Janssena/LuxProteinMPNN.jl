"""
    DecoderLayer(node_dims::Int, edge_dims::Int; hidden_dims::Int=node_dims*4, scale::Real=30)
    DecoderLayer(dims::Pair{Int,Int}; hidden_dims::Int=first(dims)*4, scale::Real=30)

Decoder layer for ProteinMPNN. Performs autoregressive message passing with causal masking.

When `enc_node` is not provided in the NamedTuple input, the layer uses its own `node` features
as the encoder features for gating. In standard ProteinMPNN, `enc_node` is always explicitly passed.
"""
struct DecoderLayer{M, F, N1<:Lux.LayerNorm, N2<:Lux.LayerNorm, S} <: Lux.AbstractLuxContainerLayer{(:message_mlp, :ff_mlp, :norm1, :norm2)}
    message_mlp::M
    ff_mlp::F
    norm1::N1
    norm2::N2
    scale::S
end

function DecoderLayer(node_dims::Int, edge_dims::Int; hidden_dims::Int=node_dims*4, scale::Real=30)
    # Message MLP input: node_dims(self) + edge_dims + node_dims(S_neighbor) + node_dims(V_neighbor)
    m_mlp = MessageMLP(node_dims * 3 + edge_dims, node_dims)
    ff = PositionWiseFF(node_dims, node_dims; hidden_dims=hidden_dims)

    return DecoderLayer(
        m_mlp, ff,
        Lux.LayerNorm((node_dims, 1); dims=1),
        Lux.LayerNorm((node_dims, 1); dims=1),
        scale
    )
end

DecoderLayer(dims::Pair{Int,Int}; hidden_dims::Int=first(dims)*4, scale::Real=30) =
    DecoderLayer(first(dims), last(dims); hidden_dims, scale)

function Lux.initialstates(rng::Random.AbstractRNG, l::DecoderLayer)
    return (
        message_mlp = Lux.initialstates(rng, l.message_mlp),
        ff_mlp = Lux.initialstates(rng, l.ff_mlp),
        norm1 = Lux.initialstates(rng, l.norm1),
        norm2 = Lux.initialstates(rng, l.norm2),
        scale = l.scale
    )
end


"""
    _fused_decoder_message(h_V, h_E, h_S, E_idx, mask_bw_fw, h_V_enc)

GPU-friendly construction of decoder message input — decomposes the fused loop
into array operations that dispatch to native GPU kernels.

Output channels: [h_V_self (C), h_E (Ce), gated h_S_neighbor (C), gated h_V_neighbor (C)]
"""
function _fused_decoder_message(h_V::AbstractArray{T, 3}, h_E::AbstractArray{T, 4},
                                h_S::AbstractArray{T, 3}, E_idx::AbstractArray{<:Integer, 3},
                                mask_bw_fw::AbstractArray{Bool, 3},
                                h_V_enc::AbstractArray{T, 3}) where T
    C, N, B = size(h_V)
    K = size(E_idx, 1)

    # Channel 1: center node features repeated along K
    h_V_self = repeat_node_features(h_V, K)

    # Gather neighbor features
    h_S_nb = gather_neighbors(h_S, E_idx)
    h_V_nb = gather_neighbors(h_V, E_idx)
    h_V_enc_nb = gather_neighbors(h_V_enc, E_idx)

    # Apply gating mask
    zero_T = zero(T)
    m = reshape(mask_bw_fw, 1, K, N, B)
    @. h_S_nb = ifelse(m, h_S_nb, zero_T)
    h_V_blend = @. ifelse(m, h_V_nb, h_V_enc_nb)

    return cat(h_V_self, h_E, h_S_nb, h_V_blend, dims=1)
end


# Old decoder forward (kept for reference / benchmarking)
function decoder_forward_old(l::DecoderLayer, inputs::Tuple, ps, st)
    h_V, h_E, h_S, E_idx, mask_V, mask_bw_fw = inputs[1:6]
    h_V_enc = length(inputs) >= 7 ? inputs[7] : h_V

    h_V_self = repeat_node_features(h_V, size(E_idx, 1))
    h_S_neighbors = gather_neighbors(h_S, E_idx)

    mbf = reshape(mask_bw_fw, 1, size(mask_bw_fw)...)
    h_S_neighbors = h_S_neighbors .* mbf

    h_V_dec_neighbors = gather_neighbors(h_V, E_idx)
    h_V_enc_neighbors = gather_neighbors(h_V_enc, E_idx)
    h_V_neighbors = mbf .* h_V_dec_neighbors .+ (1.0f0 .- mbf) .* h_V_enc_neighbors

    h_EV = cat(h_V_self, h_E, h_S_neighbors, h_V_neighbors, dims=1)

    h_message, st_m = l.message_mlp(h_EV, ps.message_mlp, st.message_mlp)

    dh = dropdims(sum(h_message, dims=2), dims=2) ./ st.scale

    h_V1, st_n1 = l.norm1(h_V .+ dh, ps.norm1, st.norm1)

    dh2, st_f = l.ff_mlp(h_V1, ps.ff_mlp, st.ff_mlp)
    h_V2, st_n2 = l.norm2(h_V1 .+ dh2, ps.norm2, st.norm2)

    mv = reshape(mask_V, 1, size(mask_V)...)
    h_V2 = h_V2 .* mv

    new_st = (message_mlp = st_m, ff_mlp = st_f, norm1 = st_n1, norm2 = st_n2, scale = st.scale)

    return (h_V2, h_E, h_S, E_idx, mask_V, mask_bw_fw, h_V_enc), new_st
end

# Core: positional args, returns NamedTuple
function (l::DecoderLayer)(node, edge, seq, neighbor_idxs, node_mask, causal_mask, enc_node, ps, st)
    T = eltype(node)

    # Fused message input: single allocation
    h_EV = _fused_decoder_message(node, edge, seq, neighbor_idxs, causal_mask, enc_node)

    # Node Update
    h_message, st_m = l.message_mlp(h_EV, ps.message_mlp, st.message_mlp)

    dh = dropdims(sum(h_message, dims=2), dims=2) ./ T(st.scale)

    h_V1, st_n1 = l.norm1(node .+ dh, ps.norm1, st.norm1)

    dh2, st_f = l.ff_mlp(h_V1, ps.ff_mlp, st.ff_mlp)
    h_V2, st_n2 = l.norm2(h_V1 .+ dh2, ps.norm2, st.norm2)

    if node_mask !== nothing
        mv = reshape(node_mask, 1, size(node_mask)...)
        @. h_V2 = ifelse(mv, h_V2, -floatmax(T))
    end

    new_st = (message_mlp = st_m, ff_mlp = st_f, norm1 = st_n1, norm2 = st_n2, scale = st.scale)

    return (; node=h_V2, edge, seq, neighbor_idxs, node_mask, causal_mask, enc_node), new_st
end

# NamedTuple wrapper
(l::DecoderLayer)(inputs::NamedTuple, ps, st) = l(
    inputs.node,
    inputs.edge,
    inputs.seq,
    inputs.neighbor_idxs,
    get(inputs, :node_mask, nothing),
    get(inputs, :causal_mask, nothing),
    get(inputs, :enc_node, inputs.node),
    ps, st
)

# Old decode_step (kept for reference / benchmarking)
function decode_step_old(l::DecoderLayer, inputs::Tuple, ps, st, t)
    h_V, h_E, h_S, E_idx, mask_V, mask_bw_fw = inputs[1:6]
    h_V_enc = length(inputs) >= 7 ? inputs[7] : h_V

    B = size(h_V, 3)
    idx = stack([E_idx[:, t[b], b] for b in 1:B], dims=2)
    h_V_neighbors = stack([h_V[:, idx[:, b], b] for b in 1:B], dims=3)
    h_S_neighbors = stack([h_S[:, idx[:, b], b] for b in 1:B], dims=3)
    mask_bw_fw_t = stack([mask_bw_fw[:, t[b], b] for b in 1:B], dims=2)
    mask_bw_fw_t_1K = reshape(mask_bw_fw_t, 1, size(mask_bw_fw_t)...)
    h_S_neighbors = h_S_neighbors .* mask_bw_fw_t_1K
    h_V_enc_neighbors = stack([h_V_enc[:, idx[:, b], b] for b in 1:B], dims=3)
    h_V_neighbors = mask_bw_fw_t_1K .* h_V_neighbors .+ (1.0f0 .- mask_bw_fw_t_1K) .* h_V_enc_neighbors
    h_E_t = stack([h_E[:, :, t[b], b] for b in 1:B], dims=3)
    h_V_self_raw = stack([h_V[:, t[b], b] for b in 1:B], dims=2)
    h_V_self = reshape(h_V_self_raw, size(h_V_self_raw, 1), 1, B)
    h_EV = cat(h_V_self .+ zeros(eltype(h_V_self), 1, size(h_E_t, 2), 1), h_E_t, h_S_neighbors, h_V_neighbors, dims=1)

    h_message, st_m = l.message_mlp(h_EV, ps.message_mlp, st.message_mlp)
    dh_t = dropdims(sum(h_message, dims=2), dims=2) ./ st.scale
    h_V_new_t = h_V_self_raw .+ dh_t
    h_V1_t_3d, st_n1 = l.norm1(reshape(h_V_new_t, size(h_V_new_t, 1), 1, :), ps.norm1, st.norm1)
    h_V1_t = dropdims(h_V1_t_3d, dims=2)
    dh2_t, st_f = l.ff_mlp(h_V1_t, ps.ff_mlp, st.ff_mlp)
    h_V2_t_3d, st_n2 = l.norm2(reshape(h_V1_t .+ dh2_t, size(h_V1_t, 1), 1, :), ps.norm2, st.norm2)
    h_V2_t = dropdims(h_V2_t_3d, dims=2)
    mask_V_t = [mask_V[t[b], b] for b in 1:B]
    h_V2_t = h_V2_t .* reshape(Float32.(mask_V_t), 1, B)
    for b in 1:B
        h_V[:, t[b], b] .= h_V2_t[:, b]
    end

    new_st = (message_mlp = st_m, ff_mlp = st_f, norm1 = st_n1, norm2 = st_n2, scale = st.scale)
    return (h_V, h_E, h_S, E_idx, mask_V, mask_bw_fw, h_V_enc), new_st
end

# Optimized decode_step — GPU-friendly, no loops
function decode_step(l::DecoderLayer, node, edge, seq, neighbor_idxs, node_mask, causal_mask, enc_node, ps, st, t)
    T = eltype(node)
    C, N, B = size(node)
    K = size(neighbor_idxs, 1)
    Ce = size(edge, 1)

    # Linear index into flattened (N, B) for per-batch positions
    t_global = t .+ (0:(B-1)) * N

    # Gather node features at position t across batch: (C, B)
    node_flat = reshape(node, C, N * B)
    node_t = node_flat[:, t_global]

    # Gather full neighbor features, then index at t[b] per batch
    h_S_nb_full = gather_neighbors(seq, neighbor_idxs)
    h_V_nb_full = gather_neighbors(node, neighbor_idxs)
    h_V_enc_nb_full = gather_neighbors(enc_node, neighbor_idxs)

    # Linear index into (K, N, B) flattened: for (k, t[b], b)
    # col-major: k + (n-1)*K + (b-1)*K*N
    k_range = reshape(1:K, K, 1)
    t_r = reshape(t, 1, B)
    b_off = reshape(0:(B-1), 1, B)
    idx_knb = k_range .+ (t_r .- 1) .* K .+ b_off .* K * N  # (K, B)

    h_S_nb = reshape(h_S_nb_full, C, K * N * B)[:, idx_knb]
    h_V_nb = reshape(h_V_nb_full, C, K * N * B)[:, idx_knb]
    h_V_enc_nb = reshape(h_V_enc_nb_full, C, K * N * B)[:, idx_knb]

    # Edge at t[b]: (Ce, K, B)
    edge_t = reshape(edge, Ce, K * N * B)[:, idx_knb]

    # Causal mask at t[b]: (K, B)
    m_t = reshape(causal_mask, K * N * B)[idx_knb]

    # Apply gating
    zero_T = zero(T)
    m_r = reshape(m_t, 1, K, B)
    @. h_S_nb = ifelse(m_r, h_S_nb, zero_T)
    h_V_blend = @. ifelse(m_r, h_V_nb, h_V_enc_nb)

    # Build message input: (C + Ce + C + C, K, B)
    node_t_r = reshape(repeat(node_t, inner=(1, K, 1)), C, K, B)
    h_EV = cat(node_t_r, edge_t, h_S_nb, h_V_blend, dims=1)

    # Message MLP → aggregate
    h_message, st_m = l.message_mlp(h_EV, ps.message_mlp, st.message_mlp)
    dh_t = dropdims(sum(h_message, dims=2), dims=2) ./ T(st.scale)

    # Node update
    node_new_t = node_t .+ dh_t
    node1_t_3d, st_n1 = l.norm1(reshape(node_new_t, C, 1, B), ps.norm1, st.norm1)
    node1_t = dropdims(node1_t_3d, dims=2)

    dh2_t, st_f = l.ff_mlp(node1_t, ps.ff_mlp, st.ff_mlp)
    node2_t_3d, st_n2 = l.norm2(reshape(node1_t .+ dh2_t, C, 1, B), ps.norm2, st.norm2)
    node2_t = dropdims(node2_t_3d, dims=2)

    # Apply node_mask for t
    if node_mask !== nothing
        neginf = -floatmax(T)
        mv = reshape(node_mask, 1, N * B)[:, t_global]
        @. node2_t = ifelse(mv, node2_t, neginf)
    end

    # Scatter-update: node[:, t[b], b] = node2_t[:, b]
    node_flat[:, t_global] .= node2_t

    new_st = (message_mlp = st_m, ff_mlp = st_f, norm1 = st_n1, norm2 = st_n2, scale = st.scale)
    return (; node, edge, seq, neighbor_idxs, node_mask, causal_mask, enc_node), new_st
end

# NamedTuple wrapper for decode_step
function decode_step(l::DecoderLayer, inputs::NamedTuple, ps, st, t)
    decode_step(
        l,
        inputs.node,
        inputs.edge,
        inputs.seq,
        inputs.neighbor_idxs,
        get(inputs, :node_mask, nothing),
        get(inputs, :causal_mask, nothing),
        get(inputs, :enc_node, inputs.node),
        ps, st, t
    )
end

# Chain support for decode_step — NamedTuple input/output
function decode_step(l::Lux.Chain, inputs::NamedTuple, ps, st, t)
    current_inputs = inputs
    new_st = []

    for layer_name in keys(ps)
        layer = l.layers[layer_name]
        layer_ps = ps[layer_name]
        layer_st = st[layer_name]

        current_inputs, lst = decode_step(layer, current_inputs, layer_ps, layer_st, t)
        push!(new_st, layer_name => lst)
    end

    return current_inputs, NamedTuple(new_st)
end
