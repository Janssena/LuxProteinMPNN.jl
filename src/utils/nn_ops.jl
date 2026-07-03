"""
    vcat_features(a, b)

Concatenate `a` and `b` along the first (feature) dimension, type-stably for any `ndims`.
`vcat` / `cat(...; dims=1)` infer to `Any` for `ndims > 2`; reshaping to a matrix, `vcat`-ing
(inferrable for matrices) and reshaping back keeps the result concretely typed.
"""
function vcat_features(a::AbstractArray{T,N}, b::AbstractArray{T,N}) where {T,N}
    Ca, Cb = size(a, 1), size(b, 1)
    rest = Base.tail(size(a))   # type-stable tail; `size(a)[2:end]` infers to `Tuple`
    return reshape(vcat(reshape(a, Ca, :), reshape(b, Cb, :)), Ca + Cb, rest...)
end

"""
    _zeros_like(ref::AbstractArray, ::Type{T}, dims...)

Allocate a zero-filled array of element type `T` and shape `dims` on the same backend (CPU/GPU)
as `ref`. Use instead of `zeros(...)` inside device-generic code, which would always allocate on
the host and cause CPU/GPU device mismatches.
"""
_zeros_like(ref::AbstractArray, ::Type{T}, dims::Integer...) where {T} = fill!(similar(ref, T, dims...), zero(T))

"""
    _to_device_like(ref::AbstractArray, x)

Move host array `x` onto the same backend as `ref` (a no-op when both are already on the same
device, e.g. CPU→CPU). Uses `MLDataDevices.get_device` — the same device API as `Lux.gpu_device()`
— so it handles every backend (CUDA/Metal/ROCm/Reactant) without backend-specific code. Used to
build small index tensors (kNN indices, decoding-order ranks) on the host and then place them on
the device for on-device gathers. Runs once per forward, not in any hot loop.
"""
_to_device_like(ref, x) = get_device(ref)(x)

"""
    _zero_masked!(x, mask::AbstractArray{Bool})

In-place: zero out entries of `x` where `mask` is `false`. The mask is broadcast against
`x` along a prepended leading (channel) dimension, so `x` of shape `(C, dims...)` is masked
by `mask` of shape `(dims...)`. This matches the PyTorch reference, which zeroes padded
entries by multiplying with the mask (rather than filling with `-floatmax`, which would
propagate `-Inf`/`NaN` through subsequent sums).
"""
@inline function _zero_masked!(x::AbstractArray{T}, mask::AbstractArray{Bool}) where T
    m = reshape(mask, 1, size(mask)...)
    @. x = ifelse(m, x, zero(T))
    return x
end

"""
    _apply_node_mask!(x, mask)

Zero out node/output features at padded positions. `x` has shape `(C, dims...)` and `mask`
has shape `(dims...)` (e.g. `(N, B)` for a full pass, or `(B,)` for a single decode step).
Dispatches to a no-op when `mask === nothing`.
"""
_apply_node_mask!(x, ::Nothing) = x
_apply_node_mask!(x::AbstractArray, mask::AbstractArray{Bool}) = _zero_masked!(x, mask)

"""
    _apply_message_mask!(h, mask)

Zero out messages from masked (padding) neighbors before they are summed. `h` has shape
`(C, K, dims...)` and `mask` has shape `(K, dims...)`. Dispatches to a no-op when
`mask === nothing`.
"""
_apply_message_mask!(h, ::Nothing) = h
_apply_message_mask!(h::AbstractArray, mask::AbstractArray{Bool}) = _zero_masked!(h, mask)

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
# Host-side per-row partial sort over a CPU distance tensor → (k, N, B) neighbour indices.
# Each query row `dist[i, :, b]` is stride-N in memory; gathering it into a contiguous scratch
# buffer before `partialsortperm!` roughly halves the sort time (cache locality) vs sorting the
# strided view directly. Used by the GPU path (distances computed on-device, copied to host).
function _knn_from_dist(dist::Array{T, 3}, k::Int) where T
    N, B = size(dist, 2), size(dist, 3)
    kk = min(k, N)
    indices = Array{Int}(undef, kk, N, B)
    buf = Vector{T}(undef, N)
    ix = Vector{Int}(undef, N)
    @inbounds for b in 1:B, i in 1:N
        for j in 1:N
            buf[j] = dist[i, j, b]
        end
        partialsortperm!(ix, buf, 1:kk; initialized=false)
        for j in 1:kk
            indices[j, i, b] = ix[j]
        end
    end
    return indices
end

# CPU: fused per-query distance + partial sort, with no `(N, N, B)` distance tensor materialised.
# For each query `i` we write the squared distances to every key into a contiguous scratch buffer
# (masked keys get a large penalty so they sort last), then `partialsortperm!` the k nearest.
# `sqrt` is skipped — it's monotonic, so k-NN ordering is unchanged — and the key mask matches the
# broadcast semantics of the generic path (`dist[i, j] penalised where key j is masked).
function get_knn_indices(X::Array{T, 3}, mask::AbstractArray{Bool, 2}, k::Int; penalty=T(1e6)) where T
    N, B = size(X, 2), size(X, 3)
    kk = min(k, N)
    indices = Array{Int}(undef, kk, N, B)
    d2 = Vector{T}(undef, N)
    ix = Vector{Int}(undef, N)
    pen2 = penalty * penalty          # compare in squared-distance space
    @inbounds for b in 1:B
        for i in 1:N
            xi1 = X[1, i, b]; xi2 = X[2, i, b]; xi3 = X[3, i, b]
            for j in 1:N
                if mask[j, b]
                    a1 = X[1, j, b] - xi1; a2 = X[2, j, b] - xi2; a3 = X[3, j, b] - xi3
                    d2[j] = a1 * a1 + a2 * a2 + a3 * a3
                else
                    d2[j] = pen2
                end
            end
            partialsortperm!(ix, d2, 1:kk; initialized=false)
            for j in 1:kk
                indices[j, i, b] = ix[j]
            end
        end
    end
    return indices
end

# GPU / other backends: distances are computed on-device, copied to the host for the per-row
# partial sort (GPUs have no efficient per-row `sortperm`), then the resulting `E_idx` is moved
# back to `X`'s backend so all downstream gathers stay on-device.
function get_knn_indices(X::AbstractArray{T, 3}, mask::AbstractArray{Bool, 2}, k::Int; penalty=T(1e6)) where T
    N, B = size(X, 2), size(X, 3)
    dist = pairwise_distances(X, X)
    m = reshape(mask, 1, N, B)
    @. dist = ifelse(m, dist, T(penalty))
    indices = _knn_from_dist(Array(dist), k)
    return _to_device_like(X, indices)
end
