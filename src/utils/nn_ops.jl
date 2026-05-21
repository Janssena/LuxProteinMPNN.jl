"""
    apply_mask!(x, mask::AbstractArray{Bool}; masked=-floatmax(eltype(x)))

In-place masking: `@. x = ifelse(mask, x, masked)`.
"""
function apply_mask!(x::AbstractArray{T}, mask::AbstractArray{Bool}; masked=-floatmax(T)) where T
    @. x = ifelse(mask, x, masked)
    return x
end

"""
    apply_mask!(x, mask::Nothing; kwargs...)

No-op for `nothing` mask.
"""
apply_mask!(x, ::Nothing; kwargs...) = x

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
    return reshape(repeat(h_V, inner=(1, K, 1)), C, K, N, B)
end

function expand_node_features(h_V::AbstractArray{T, 3}, K::Int) where T
    C, N, B = size(h_V)
    return reshape(h_V, C, 1, N, B)
end

"""
    gather_neighbors!(out, h_V::AbstractArray{T, 3}, E_idx::AbstractArray{<:Integer, 3})

In-place version of gather_neighbors -- writes into pre-allocated buffer.
"""
function gather_neighbors!(out::AbstractArray{T, 4}, h_V::AbstractArray{T, 3},
                           E_idx::AbstractArray{<:Integer, 3}) where T
    C, N, B = size(h_V)
    K = size(E_idx, 1)
    batch_offset = reshape(0:N:(B-1)*N, 1, 1, B)
    G_idx = E_idx .+ batch_offset
    h_V_flat = reshape(h_V, C, N * B)
    copyto!(out, reshape(h_V_flat[:, G_idx], C, K, N, B))
    return out
end

"""
    pairwise_distances(X::AbstractArray{T, 3}, Y::AbstractArray{T, 3})

Compute pairwise distances between sets of points.
X: (3, N, B), Y: (3, M, B) -> Output: (N, M, B)
"""
function pairwise_distances(X::AbstractArray{T, 3}, Y::AbstractArray{T, 3}; epsilon=T(1e-6)) where T
    # (3, N, 1, B) .- (3, 1, M, B) -> (3, N, M, B)
    diff = reshape(X, 3, size(X, 2), 1, size(X, 3)) .- reshape(Y, 3, 1, size(Y, 2), size(Y, 3))
    return reshape(sqrt.(sum(abs2, diff, dims=1) .+ T(epsilon)), size(X, 2), size(Y, 2), size(X, 3))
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
    get_knn_indices(X::AbstractArray{T, 3}, mask::AbstractArray{Bool, 2}, k::Int)

Compute k-NN indices for points. Uses recycled scratch buffer to avoid allocations.
Input: X (3, N, B), mask (N, B)
Output: (k, N, B)
"""
function get_knn_indices(X::AbstractArray{T, 3}, mask::AbstractArray{Bool, 2}, k::Int; penalty=T(1e6)) where T
    N, B = size(X, 2), size(X, 3)
    dist = pairwise_distances(X, X)

    m = reshape(mask, 1, N, B)
    @. dist = ifelse(m, dist, T(penalty))

    indices = zeros(Int, k, N, B)
    perm_buf = collect(1:N)
    for b in 1:B
        for i in 1:N
            sortperm!(perm_buf, @view(dist[i, :, b]); alg=Base.Sort.PartialQuickSort(k))
            for j in 1:k
                indices[j, i, b] = perm_buf[j]
            end
        end
    end
    return indices
end
