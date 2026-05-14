module Encoder

using Lux
using ..NNOps
using ..Blocks

export EncoderLayer

struct EncoderLayer{M1, M2, F, N1<:Lux.LayerNorm, N2<:Lux.LayerNorm, N3<:Lux.LayerNorm} <: Lux.AbstractLuxContainerLayer{(:message_mlp, :edge_mlp, :ff_mlp, :norm1, :norm2, :norm3)}
    message_mlp::M1
    edge_mlp::M2
    ff_mlp::F
    norm1::N1
    norm2::N2
    norm3::N3
    scale::Float32
end

function EncoderLayer(node_dims::Int, edge_dims::Int; hidden_dims::Int=node_dims*4, scale::Real=30.0f0)
    # Message MLP input: node_dims (center) + edge_dims + node_dims (neighbor)
    m_mlp = MessageMLP(node_dims * 2 + edge_dims, node_dims)
    e_mlp = MessageMLP(node_dims * 2 + edge_dims, edge_dims)
    ff = PositionWiseFF(node_dims, node_dims; hidden_dims=hidden_dims)
    
    return EncoderLayer(
        m_mlp, e_mlp, ff,
        Lux.LayerNorm((node_dims, 1); dims=1), 
        Lux.LayerNorm((node_dims, 1); dims=1), 
        Lux.LayerNorm((edge_dims, 1, 1); dims=1),
        Float32(scale)
    )
end

function (l::EncoderLayer)(inputs::Tuple, ps, st)
    h_V, h_E, E_idx, mask_V, mask_attend = inputs
    
    h_V_center = NNOps.repeat_node_features(h_V, size(E_idx, 1))
    h_V_neighbors = NNOps.gather_neighbors(h_V, E_idx)
    
    # Concatenate along channel dimension: (2*Cv + Ce, K, N, B)
    h_EV = cat(h_V_center, h_E, h_V_neighbors, dims=1)
    
    # 2. Node Update
    h_message, st_m = l.message_mlp(h_EV, ps.message_mlp, st.message_mlp)
    
    # Apply mask_attend (K, N, B)
    # Reshape mask to (1, K, N, B)
    ma = reshape(mask_attend, 1, size(mask_attend)...)
    h_message = h_message .* ma
    
    # Aggregate messages: (C, N, B)
    dh = dropdims(sum(h_message, dims=2), dims=2) ./ l.scale
    
    h_V1, st_n1 = l.norm1(h_V .+ dh, ps.norm1, st.norm1)
    
    # Feed-forward
    dh2, st_f = l.ff_mlp(h_V1, ps.ff_mlp, st.ff_mlp)
    h_V2, st_n2 = l.norm2(h_V1 .+ dh2, ps.norm2, st.norm2)
    
    # Apply mask_V (N, B)
    mv = reshape(mask_V, 1, size(mask_V)...)
    h_V2 = h_V2 .* mv
    
    # 3. Edge Update
    # Re-compute message input with updated node features
    h_V2_center = NNOps.repeat_node_features(h_V2, size(E_idx, 1))
    h_V2_neighbors = NNOps.gather_neighbors(h_V2, E_idx)
    h_EV2 = cat(h_V2_center, h_E, h_V2_neighbors, dims=1)
    
    h_message_e, st_e = l.edge_mlp(h_EV2, ps.edge_mlp, st.edge_mlp)
    h_E2, st_n3 = l.norm3(h_E .+ h_message_e, ps.norm3, st.norm3)
    
    # Update states
    new_st = (
        message_mlp = st_m,
        edge_mlp = st_e,
        ff_mlp = st_f,
        norm1 = st_n1,
        norm2 = st_n2,
        norm3 = st_n3
    )
    
    return (h_V2, h_E2, E_idx, mask_V, mask_attend), new_st
end

end # module
