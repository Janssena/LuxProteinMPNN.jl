"""
    DecoderLayer(node_dims::Int, edge_dims::Int; hidden_dims::Int=node_dims*4, scale::Real=30, gelu=Lux.gelu)
    DecoderLayer(dims::Pair{Int,Int}; hidden_dims::Int=first(dims)*4, scale::Real=30, gelu=Lux.gelu)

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

function DecoderLayer(node_dims::Int, edge_dims::Int; hidden_dims::Int=node_dims*4, scale::Real=30, gelu=Lux.gelu)
    # Message MLP input: node_dims(self) + edge_dims + node_dims(S_neighbor) + node_dims(V_neighbor)
    m_mlp = MessageMLP(node_dims * 3 + edge_dims, node_dims; gelu)
    ff = PositionWiseFF(node_dims, node_dims; hidden_dims, gelu)

    return DecoderLayer(
        m_mlp, ff,
        Lux.LayerNorm((node_dims, 1); dims=1),
        Lux.LayerNorm((node_dims, 1); dims=1),
        scale
    )
end

DecoderLayer(dims::Pair{Int,Int}; hidden_dims::Int=first(dims)*4, scale::Real=30, gelu=Lux.gelu) =
    DecoderLayer(first(dims), last(dims); hidden_dims, scale, gelu)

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

Construct the decoder message input with channels
`[h_V_self (C); h_E (Ce); gated h_S_neighbor (C); blended h_V_neighbor (C)]` → `(3C + Ce, K, N, B)`.

`h_S_neighbor` is zeroed where `mask_bw_fw` is false; `h_V_neighbor` blends the current-node
neighbor (visible positions) with the encoder-node neighbor (masked positions).

The generic method uses array operations (gather + broadcast + `cat`) so it runs on any backend.
A CPU-only (`Array`) method uses a single fused loop, avoiding the four large temporaries the
generic path allocates.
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

# Dispatch on the float arrays being CPU `Array`s; the neighbour-index and boolean-mask arrays
# are left as `AbstractArray` so a `BitArray` causal mask (produced by `.<` / `.&`) still hits
# this fast path rather than the generic one.
function _fused_decoder_message(h_V::Array{T, 3}, h_E::Array{T, 4},
                                h_S::Array{T, 3}, E_idx::AbstractArray{<:Integer, 3},
                                mask_bw_fw::AbstractArray{Bool, 3},
                                h_V_enc::Array{T, 3}) where T
    C, N, B = size(h_V)
    K = size(E_idx, 1)
    Ce = size(h_E, 1)
    Co = 3C + Ce
    out = Array{T}(undef, Co, K, N, B)
    z = zero(T)
    @inbounds for b in 1:B, n in 1:N, k in 1:K
        nbr = E_idx[k, n, b]
        gate = mask_bw_fw[k, n, b]
        for c in 1:C
            out[c, k, n, b] = h_V[c, n, b]                              # self
        end
        for c in 1:Ce
            out[C + c, k, n, b] = h_E[c, k, n, b]                       # edge
        end
        for c in 1:C
            out[C + Ce + c, k, n, b] = gate ? h_S[c, nbr, b] : z        # gated h_S neighbor
        end
        for c in 1:C
            out[C + Ce + C + c, k, n, b] = gate ? h_V[c, nbr, b] : h_V_enc[c, nbr, b]  # blend
        end
    end
    return out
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
function (l::DecoderLayer)(node::AbstractArray{T}, edge, seq, neighbor_idxs, node_mask, causal_mask, enc_node, ps, st) where T
    # Fused message input: single allocation
    h_EV = _fused_decoder_message(node, edge, seq, neighbor_idxs, causal_mask, enc_node)

    # Node Update
    h_message, st_m = l.message_mlp(h_EV, ps.message_mlp, st.message_mlp)

    dh = dropdims(sum(h_message, dims=2), dims=2) ./ T(st.scale)

    h_V1, st_n1 = l.norm1(node .+ dh, ps.norm1, st.norm1)

    dh2, st_f = l.ff_mlp(h_V1, ps.ff_mlp, st.ff_mlp)
    h_V2, st_n2 = l.norm2(h_V1 .+ dh2, ps.norm2, st.norm2)

    # Zero out padded node outputs (matches the PyTorch reference `h_V = mask_V * h_V`).
    _apply_node_mask!(h_V2, node_mask)

    new_st = (message_mlp = st_m, ff_mlp = st_f, norm1 = st_n1, norm2 = st_n2, scale = st.scale)

    return (; node=h_V2, edge, seq, neighbor_idxs, node_mask, causal_mask, enc_node), new_st
end

# NamedTuple forward — the full parallel decode (scoring). Used whenever the inputs do NOT carry a
# decode position `t`.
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

# Autoregressive single-step forward (sampling). Dispatch is on the input carrying a `:t` field:
# this fully-keyed NamedTuple method is more specific than the generic one above, so a decoder
# `Lux.Chain` fed such inputs runs one `decode_step` per layer natively — no bespoke chain walker.
# `t` is re-emitted so the next layer in the chain also decodes instead of falling through.
function (l::DecoderLayer)(inputs::NamedTuple{(:node, :edge, :seq, :neighbor_idxs, :node_mask, :causal_mask, :enc_node, :t)}, ps, st)
    out, new_st = decode_step(
        l, inputs.node, inputs.edge, inputs.seq, inputs.neighbor_idxs,
        inputs.node_mask, inputs.causal_mask, inputs.enc_node, ps, st, inputs.t,
    )
    return merge(out, (; t = inputs.t)), new_st
end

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
function decode_step(l::DecoderLayer, node::AbstractArray{T}, edge, seq, neighbor_idxs, node_mask, causal_mask, enc_node, ps, st, t) where T
    C, N, B = size(node)
    K = size(neighbor_idxs, 1)
    Ce = size(edge, 1)

    # Linear index into flattened (N, B) for per-batch positions
    t_global = t .+ (0:(B-1)) * N

    # Gather node features at position t across batch: (C, B)
    node_flat = reshape(node, C, N * B)
    node_t = node_flat[:, t_global]

    # Linear index into (K, N, B) flattened: for (k, t[b], b)
    # col-major: k + (n-1)*K + (b-1)*K*N
    k_range = reshape(1:K, K, 1)
    t_r = reshape(t, 1, B)
    b_off = reshape(0:(B-1), 1, B)
    idx_knb = k_range .+ (t_r .- 1) .* K .+ b_off .* K * N  # (K, B)

    # Gather neighbor features ONLY at the queried positions t[b]. Gathering the full
    # (C, K, N, B) tensor each step and slicing one column is O(N) wasted work per step
    # (O(N^2) over a full sampling pass); index the K neighbors of position t directly.
    E_t = reshape(neighbor_idxs, K * N * B)[idx_knb]        # (K, B) neighbor node indices
    G = E_t .+ reshape(0:N:(B - 1) * N, 1, B)               # (K, B) global (N,B) column index
    h_S_nb = reshape(seq, C, N * B)[:, G]
    h_V_nb = node_flat[:, G]
    h_V_enc_nb = reshape(enc_node, C, N * B)[:, G]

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

    # Zero out padded positions at t (matches the PyTorch reference `h_V = mask_V * h_V`).
    mask_t = node_mask === nothing ? nothing : reshape(node_mask, N * B)[t_global]
    _apply_node_mask!(node2_t, mask_t)

    # Scatter-update: node[:, t[b], b] = node2_t[:, b]
    node_flat[:, t_global] .= node2_t

    new_st = (message_mlp = st_m, ff_mlp = st_f, norm1 = st_n1, norm2 = st_n2, scale = st.scale)
    return (; node, edge, seq, neighbor_idxs, node_mask, causal_mask, enc_node), new_st
end
