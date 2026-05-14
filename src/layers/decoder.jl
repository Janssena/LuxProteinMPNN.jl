module Decoder

using Lux
using ..NNOps
using ..Blocks

export DecoderLayer, decode_step

struct DecoderLayer{M, F, N1<:Lux.LayerNorm, N2<:Lux.LayerNorm} <: Lux.AbstractLuxContainerLayer{(:message_mlp, :ff_mlp, :norm1, :norm2)}
    message_mlp::M
    ff_mlp::F
    norm1::N1
    norm2::N2
    scale::Float32
end

function DecoderLayer(node_dims::Int, edge_dims::Int; hidden_dims::Int=node_dims*4, scale::Real=30.0f0)
    # Message MLP input: node_dims(self) + edge_dims + node_dims(S_neighbor) + node_dims(V_neighbor)
    m_mlp = MessageMLP(node_dims * 3 + edge_dims, node_dims)
    ff = PositionWiseFF(node_dims, node_dims; hidden_dims=hidden_dims)
    
    return DecoderLayer(
        m_mlp, ff,
        Lux.LayerNorm((node_dims, 1); dims=1), 
        Lux.LayerNorm((node_dims, 1); dims=1), 
        Float32(scale)
    )
end

function (l::DecoderLayer)(inputs::Tuple, ps, st)
    h_V, h_E, h_S, E_idx, mask_V, mask_bw_fw = inputs
    
    # 1. Prepare message input
    # h_V is (C, N, B)
    h_V_self = NNOps.repeat_node_features(h_V, size(E_idx, 1))
    h_V_neighbors = NNOps.gather_neighbors(h_V, E_idx)
    h_S_neighbors = NNOps.gather_neighbors(h_S, E_idx)
    
    # Concatenate along channel dimension: (3*Cv + Ce, K, N, B)
    h_EV = cat(h_V_self, h_E, h_S_neighbors, h_V_neighbors, dims=1)
    
    # 2. Node Update
    h_message, st_m = l.message_mlp(h_EV, ps.message_mlp, st.message_mlp)
    
    # Apply mask (e.g. mask_bw)
    # mask_bw_fw: (K, N, B) -> (1, K, N, B)
    mbf = reshape(mask_bw_fw, 1, size(mask_bw_fw)...)
    h_message = h_message .* mbf
    
    # Aggregate messages: (C, N, B)
    dh = dropdims(sum(h_message, dims=2), dims=2) ./ l.scale
    
    h_V1, st_n1 = l.norm1(h_V .+ dh, ps.norm1, st.norm1)
    
    # Feed-forward
    dh2, st_f = l.ff_mlp(h_V1, ps.ff_mlp, st.ff_mlp)
    h_V2, st_n2 = l.norm2(h_V1 .+ dh2, ps.norm2, st.norm2)
    
    # Apply mask_V (N, B)
    mv = reshape(mask_V, 1, size(mask_V)...)
    h_V2 = h_V2 .* mv
    
    new_st = (
        message_mlp = st_m,
        ff_mlp = st_f,
        norm1 = st_n1,
        norm2 = st_n2
    )
    
    return (h_V2, h_E, h_S, E_idx, mask_V, mask_bw_fw), new_st
end

# Specialized step for autoregressive decoding (only update residue t)
# t is a vector of indices for batching, e.g. [t_b1, t_b2, ...]
function decode_step(l::DecoderLayer, inputs::Tuple, ps, st, t)
    h_V, h_E, h_S, E_idx, mask_V, mask_bw_fw = inputs
    # h_V: (C, N, B), h_E: (Ce, K, N, B), h_S: (C, N, B)
    # E_idx: (K, N, B), mask_bw_fw: (K, N, B)
    
    # 1. Gather neighbors for current residue t across batch
    B = size(h_V, 3)
    # idx: (K, B)
    idx = stack([E_idx[:, t[b], b] for b in 1:B], dims=2)
    
    # h_V_neighbors: (C, K, B)
    h_V_neighbors = stack([h_V[:, idx[:, b], b] for b in 1:B], dims=3)
    # h_S_neighbors: (C, K, B)
    h_S_neighbors = stack([h_S[:, idx[:, b], b] for b in 1:B], dims=3)
    
    # h_E_t: (Ce, K, B)
    h_E_t = stack([h_E[:, :, t[b], b] for b in 1:B], dims=3)
    
    # h_V_self: (C, B) -> (C, 1, B)
    h_V_self_raw = stack([h_V[:, t[b], b] for b in 1:B], dims=2)
    h_V_self = reshape(h_V_self_raw, size(h_V_self_raw, 1), 1, B)
    
    # Concatenate: (3*Cv + Ce, K, B)
    # h_V_self will broadcast over K
    h_EV = cat(h_V_self .+ zeros(eltype(h_V_self), 1, size(h_E_t, 2), 1), h_E_t, h_S_neighbors, h_V_neighbors, dims=1)
    
    # 2. Message MLP
    h_message, st_m = l.message_mlp(h_EV, ps.message_mlp, st.message_mlp)
    
    # mask_bw_fw_t: (K, B)
    mask_bw_fw_t = stack([mask_bw_fw[:, t[b], b] for b in 1:B], dims=2)
    h_message = h_message .* reshape(mask_bw_fw_t, 1, size(mask_bw_fw_t)...)
    
    # Aggregate: (C, B)
    dh_t = dropdims(sum(h_message, dims=2), dims=2) ./ l.scale
    
    # Update residue t in h_V
    h_V_new_t = h_V_self_raw .+ dh_t
    # Reshape to 3D for Lux.LayerNorm((node_dims, 1))
    h_V1_t_3d, st_n1 = l.norm1(reshape(h_V_new_t, size(h_V_new_t, 1), 1, :), ps.norm1, st.norm1)
    h_V1_t = dropdims(h_V1_t_3d, dims=2)
    
    # Feed-forward
    dh2_t, st_f = l.ff_mlp(h_V1_t, ps.ff_mlp, st.ff_mlp)
    # Reshape to 3D
    h_V2_t_3d, st_n2 = l.norm2(reshape(h_V1_t .+ dh2_t, size(h_V1_t, 1), 1, :), ps.norm2, st.norm2)
    h_V2_t = dropdims(h_V2_t_3d, dims=2)
    
    # Apply mask_V for t
    mask_V_t = [mask_V[t[b], b] for b in 1:B] # (B,)
    h_V2_t = h_V2_t .* reshape(Float32.(mask_V_t), 1, B)
    
    # Update h_V in-place (functionally)
    h_V_out = copy(h_V)
    for b in 1:B
        h_V_out[:, t[b], b] .= h_V2_t[:, b]
    end
    
    new_st = (
        message_mlp = st_m,
        ff_mlp = st_f,
        norm1 = st_n1,
        norm2 = st_n2
    )
    
    return (h_V_out, h_E, h_S, E_idx, mask_V, mask_bw_fw), new_st
end

# Chain support for decode_step
function decode_step(l::Lux.Chain, inputs::Tuple, ps, st, t)
    # Recursively apply decode_step to each layer
    # We assume all layers in the chain support decode_step
    # For our ProteinMPNN decoder, this is true (they are all DecoderLayers)
    
    # Lux.Chain ps and st are NamedTuples like (layer_1=..., layer_2=...)
    current_inputs = inputs
    new_st = []
    
    # Chain stores layers in its 'layers' field (which is a NamedTuple)
    # But we can iterate over the layers using keys(ps) to match parameters
    for (i, layer_name) in enumerate(keys(ps))
        layer = l.layers[layer_name]
        layer_ps = ps[layer_name]
        layer_st = st[layer_name]
        
        current_inputs, lst = decode_step(layer, current_inputs, layer_ps, layer_st, t)
        push!(new_st, layer_name => lst)
    end
    
    return current_inputs, NamedTuple(new_st)
end

end # module
