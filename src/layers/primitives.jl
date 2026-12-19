# The hidden layers default to Lux's tanh approximation of GELU.

"""
    PositionWiseFF(in_dims::Int, out_dims::Int; hidden_dims::Int=in_dims*4, gelu=Lux.gelu)
    PositionWiseFF(dims::Pair{Int,Int}; hidden_dims::Int=first(dims)*4, gelu=Lux.gelu)

Position-wise Feed-Forward Network.
"""
function PositionWiseFF(in_dims::Int, out_dims::Int; hidden_dims::Int=in_dims*4, gelu=Lux.gelu)
    return Lux.Chain(
        Lux.Dense(in_dims => hidden_dims, gelu),
        Lux.Dense(hidden_dims => out_dims)
    )
end

PositionWiseFF(dims::Pair{Int,Int}; hidden_dims::Int=first(dims)*4, gelu=Lux.gelu) =
    PositionWiseFF(first(dims), last(dims); hidden_dims, gelu)


"""
    MessageMLP(in_dims::Int, out_dims::Int; hidden_dims::Int=out_dims, gelu=Lux.gelu)
    MessageMLP(dims::Pair{Int,Int}; hidden_dims::Int=last(dims), gelu=Lux.gelu)

MLP used in message passing.
"""
function MessageMLP(in_dims::Int, out_dims::Int; hidden_dims::Int=out_dims, gelu=Lux.gelu)
    return Lux.Chain(
        Lux.Dense(in_dims => hidden_dims, gelu),
        Lux.Dense(hidden_dims => hidden_dims, gelu),
        Lux.Dense(hidden_dims => out_dims)
    )
end

MessageMLP(dims::Pair{Int,Int}; hidden_dims::Int=last(dims), gelu=Lux.gelu) =
    MessageMLP(first(dims), last(dims); hidden_dims, gelu)
