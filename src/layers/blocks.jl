module Blocks

using Lux
using Random
using Statistics
using SpecialFunctions
using ..NNOps

export PositionWiseFF, MessageMLP, EdgeProjection, gelu_exact

# Exact GeLU as used in ProteinMPNN
gelu_exact(x::T) where {T<:Number} = T(0.5) * x * (one(T) + erf(x / sqrt(T(2.0))))
gelu_exact(x::AbstractArray) = gelu_exact.(x)



"""
    PositionWiseFF(in_dims::Int, out_dims::Int; hidden_dims::Int=in_dims*4)

Position-wise Feed-Forward Network.
"""
function PositionWiseFF(in_dims::Int, out_dims::Int; hidden_dims::Int=in_dims*4)
    return Chain(
        Dense(in_dims => hidden_dims, gelu_exact),
        Dense(hidden_dims => out_dims)
    )
end

"""
    MessageMLP(in_dims::Int, out_dims::Int; hidden_dims::Int=in_dims)

MLP used in message passing.
"""
function MessageMLP(in_dims::Int, out_dims::Int; hidden_dims::Int=out_dims)
    return Chain(
        Dense(in_dims => hidden_dims, gelu_exact),
        Dense(hidden_dims => hidden_dims, gelu_exact),
        Dense(hidden_dims => out_dims)
    )
end

"""
    EdgeProjection(pos_dim::Int, rbf_dim::Int, out_dim::Int)

Projects positional and RBF features into the edge embedding space.
"""
struct EdgeProjection <: Lux.AbstractLuxContainerLayer{(:pos_proj, :edge_proj, :norm)}
    pos_proj::Dense
    edge_proj::Dense
    norm::Lux.LayerNorm
end

function EdgeProjection(pos_dim::Int, rbf_dim::Int, out_dim::Int; hidden_dim::Int=16)
    return EdgeProjection(
        Dense(pos_dim => hidden_dim),
        Dense(hidden_dim + rbf_dim => out_dim, use_bias=false),
        Lux.LayerNorm((out_dim, 1, 1); dims=1)
    )
end

function (l::EdgeProjection)(inputs::Tuple, ps, st)
    pos_onehot, rbf_all = inputs
    
    # pos_onehot: (pos_dim, K, N, B)
    # rbf_all: (rbf_dim, K, N, B)
    
    e_pos, st_p = l.pos_proj(pos_onehot, ps.pos_proj, st.pos_proj)
    
    # Concat along channel dimension: (out_dim + rbf_dim, K, N, B)
    e_concat = cat(e_pos, rbf_all, dims=1)
    
    e_emb, st_e = l.edge_proj(e_concat, ps.edge_proj, st.edge_proj)
    e_norm, st_n = l.norm(e_emb, ps.norm, st.norm)
    
    return e_norm, (pos_proj=st_p, edge_proj=st_e, norm=st_n)
end

end # module
