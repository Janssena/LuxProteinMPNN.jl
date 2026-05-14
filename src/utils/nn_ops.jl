module NNOps

using LinearAlgebra

"""
    gather_neighbors(h_V::AbstractArray{T, 3}, E_idx::AbstractArray{<:Integer, 3})

Gather node features from neighbors.
Input:
- h_V: (C, N, B)
- E_idx: (K, N, B)
Output:
- (C, K, N, B)
"""
function gather_neighbors(h_V::AbstractArray{T, 3}, E_idx::AbstractArray{<:Integer, 3}) where T
    C, N, B = size(h_V)
    K = size(E_idx, 1)
    
    # spatial_idx maps (k, n, b) to a linear index in (N, B)
    # E_idx[k, n, b] gives the neighbor index (1:N)
    # We add (b-1)*N to get the global index in the flattened spatial dimensions
    
    # Create a batch offset: (1, 1, B)
    batch_offset = reshape(0:N:(B-1)*N, 1, 1, B)
    
    # Global indices: (K, N, B)
    G_idx = E_idx .+ batch_offset
    
    # Flatten h_V spatial dimensions: (C, N*B)
    h_V_flat = reshape(h_V, C, N * B)
    
    # Vectorized gather: (C, K, N, B)
    out = h_V_flat[:, G_idx]
    
    return reshape(out, C, K, N, B)
end


function repeat_node_features(h_V::AbstractArray{T, 3}, K::Int) where T
    C, N, B = size(h_V)
    # Using inner=(1, K, 1) repeats each node's features K times
    return reshape(repeat(h_V, inner=(1, K, 1)), C, K, N, B)
end

# Efficient version without repeat (for broadcasting only)
function expand_node_features(h_V::AbstractArray{T, 3}, K::Int) where T
    C, N, B = size(h_V)
    # (C, 1, N, B) -> broadcast to (C, K, N, B)
    return reshape(h_V, C, 1, N, B)
end

"""
    pairwise_distances(X::AbstractArray{T, 3}, Y::AbstractArray{T, 3})

Compute pairwise distances between sets of points.
X: (3, N, B), Y: (3, M, B) -> Output: (N, M, B)
"""
function pairwise_distances(X::AbstractArray{T, 3}, Y::AbstractArray{T, 3}) where T
    # (3, N, 1, B) .- (3, 1, M, B) -> (3, N, M, B)
    diff = reshape(X, 3, size(X, 2), 1, size(X, 3)) .- reshape(Y, 3, 1, size(Y, 2), size(Y, 3))
    return reshape(sqrt.(sum(abs2, diff, dims=1) .+ T(1e-6)), size(X, 2), size(Y, 2), size(X, 3))
end

"""
    rowwise_cross(b::AbstractArray{T, 3}, c::AbstractArray{T, 3})

Compute cross product for each point in the batch.
Input: (3, N, B) -> Output: (3, N, B)
"""
function rowwise_cross(b::AbstractArray{T, 3}, c::AbstractArray{T, 3}) where T
    out = similar(b)
    out[1, :, :] .= @view(b[2, :, :]) .* @view(c[3, :, :]) .- @view(b[3, :, :]) .* @view(c[2, :, :])
    out[2, :, :] .= @view(b[3, :, :]) .* @view(c[1, :, :]) .- @view(b[1, :, :]) .* @view(c[3, :, :])
    out[3, :, :] .= @view(b[1, :, :]) .* @view(c[2, :, :]) .- @view(b[2, :, :]) .* @view(c[1, :, :])
    return out
end

"""
    get_knn_indices(X::AbstractArray{T, 3}, mask::AbstractArray{T, 2}, k::Int)

Compute k-NN indices for points.
Input: X (3, N, B), mask (N, B)
Output: (k, N, B)
"""
function get_knn_indices(X::AbstractArray{T, 3}, mask::AbstractArray{T, 2}, k::Int) where T
    N, B = size(X, 2), size(X, 3)
    dist = pairwise_distances(X, X) # (N, N, B)
    
    # Add large value where mask is 0 to avoid selecting masked residues
    m = reshape(mask, 1, N, B)
    dist = dist .+ (1.0f0 .- m) .* 1.0f6
    
    indices = zeros(Int, k, N, B)
    for b in 1:B
        for i in 1:N
            # Get indices of k smallest distances
            p = partialsortperm(view(dist, i, :, b), 1:k)
            indices[:, i, b] .= p
        end
    end
    return indices
end

end # module
