# GeLU activation
# NNlib.gelu uses tanh approximation (~2x faster than exact erf, negligible numerical diff)
gelu_exact(x::T) where {T<:Number} = T(0.5) * x * (one(T) + erf(x / sqrt(T(2.0))))
gelu_exact(x::AbstractArray) = Lux.gelu(x)


"""
    PositionWiseFF(in_dims::Int, out_dims::Int; hidden_dims::Int=in_dims*4)
    PositionWiseFF(dims::Pair{Int,Int}; hidden_dims::Int=first(dims)*4)

Position-wise Feed-Forward Network.
"""
function PositionWiseFF(in_dims::Int, out_dims::Int; hidden_dims::Int=in_dims*4)
    return Lux.Chain(
        Lux.Dense(in_dims => hidden_dims, gelu_exact),
        Lux.Dense(hidden_dims => out_dims)
    )
end

PositionWiseFF(dims::Pair{Int,Int}; hidden_dims::Int=first(dims)*4) =
    PositionWiseFF(first(dims), last(dims); hidden_dims)


"""
    MessageMLP(in_dims::Int, out_dims::Int; hidden_dims::Int=in_dims)
    MessageMLP(dims::Pair{Int,Int}; hidden_dims::Int=last(dims))

MLP used in message passing.
"""
function MessageMLP(in_dims::Int, out_dims::Int; hidden_dims::Int=out_dims)
    return Lux.Chain(
        Lux.Dense(in_dims => hidden_dims, gelu_exact),
        Lux.Dense(hidden_dims => hidden_dims, gelu_exact),
        Lux.Dense(hidden_dims => out_dims)
    )
end

MessageMLP(dims::Pair{Int,Int}; hidden_dims::Int=last(dims)) =
    MessageMLP(first(dims), last(dims); hidden_dims)
