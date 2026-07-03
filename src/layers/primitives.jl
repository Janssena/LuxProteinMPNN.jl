# The message and feed-forward MLPs use Lux's built-in `gelu` (tanh approximation). LuxLib
# applies it through its optimised activation path — SLEEFPirates-vectorised on CPU and a
# native device kernel on GPU — so the activation is never the bottleneck and we inherit any
# future Lux/LuxLib activation improvements for free.

"""
    PositionWiseFF(in_dims::Int, out_dims::Int; hidden_dims::Int=in_dims*4)
    PositionWiseFF(dims::Pair{Int,Int}; hidden_dims::Int=first(dims)*4)

Position-wise Feed-Forward Network.
"""
function PositionWiseFF(in_dims::Int, out_dims::Int; hidden_dims::Int=in_dims*4)
    return Lux.Chain(
        Lux.Dense(in_dims => hidden_dims, Lux.gelu),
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
        Lux.Dense(in_dims => hidden_dims, Lux.gelu),
        Lux.Dense(hidden_dims => hidden_dims, Lux.gelu),
        Lux.Dense(hidden_dims => out_dims)
    )
end

MessageMLP(dims::Pair{Int,Int}; hidden_dims::Int=last(dims)) =
    MessageMLP(first(dims), last(dims); hidden_dims)
