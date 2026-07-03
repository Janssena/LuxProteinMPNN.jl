const RBF_EDGE_PAIRS = [
    (2, 2), (1, 1), (3, 3), (4, 4), (5, 5),
    (2, 1), (2, 3), (2, 4), (2, 5), (1, 3),
    (1, 4), (1, 5), (5, 3), (5, 4), (4, 3),
    (1, 2), (3, 2), (4, 2), (5, 2), (3, 1),
    (4, 1), (5, 1), (3, 5), (4, 5), (3, 4),
]

# Precomputed RBF centers and bandwidth for default parameters (D_min=2, D_max=22, D_count=16)
const _RBF_MU = Float32[range(2.0f0, 22.0f0, 16)...]
const _RBF_SIGMA = (22.0f0 - 2.0f0) / 16

# Physical constants
const CB_A = -0.58273431f0
const CB_B = 0.56802827f0
const CB_C = -0.54067466f0

"""
    rbf_encode(D::AbstractArray{T}) where T

Radial Basis Function encoding for distances using precomputed centers and bandwidth.
Default parameters: `D_min=2.0`, `D_max=22.0`, `D_count=16`.
Output dimension: `(16, ...)`

For custom parameters, use `rbf_encode(D, D_min, D_max, D_count)`.
"""
function rbf_encode(D::AbstractArray{T}) where T
    mu = T.(_RBF_MU)
    sigma = T(_RBF_SIGMA)
    D_r = reshape(D, 1, size(D)...)
    mu_r = reshape(mu, 16, 1, 1, 1)
    return @. exp(-abs2((D_r - mu_r) / sigma))
end

"""
    rbf_encode(D::AbstractArray{T}, D_min::T, D_max::T, D_count::Integer) where T

RBF encoding with user-defined centers and bandwidth.
"""
function rbf_encode(D::AbstractArray{T}, D_min::T, D_max::T, D_count::Integer) where T
    # Centres `mu = range(D_min, D_max, D_count)` are computed inline from an *integer* index
    # inside the fused broadcast. A materialised host `Vector` (or a `LinRange`, whose getindex
    # uses Float64) fails to compile in a GPU kernel; an integer `UnitRange` and Float32 scalars
    # do, so the whole encoding runs on-device.
    sigma = (D_max - D_min) / D_count
    mu_step = (D_max - D_min) / (D_count - 1)          # spacing of range(D_min, D_max, D_count)
    D_r = reshape(D, 1, size(D)...)
    m_idx = reshape(0:(D_count - 1), D_count, 1, 1, 1)  # integer range → GPU-safe
    return @. exp(-abs2((D_r - (D_min + mu_step * m_idx)) / sigma))
end

"""
    rbf_encode!(out::AbstractArray{T}, D::AbstractArray{T}) where T

In-place RBF encoding using precomputed constants.
"""
function rbf_encode!(out::AbstractArray{T}, D::AbstractArray{T}) where T
    mu = T.(_RBF_MU)
    sigma = T(_RBF_SIGMA)
    D_r = reshape(D, 1, size(D)...)
    mu_r = reshape(mu, 16, 1, 1, 1)
    @. out = exp(-abs2((D_r - mu_r) / sigma))
    return out
end

"""
    rbf_encode!(out::AbstractArray{T}, D::AbstractArray{T}, D_min::T, D_max::T, D_count::Integer) where T

In-place RBF encoding with user-defined parameters.
"""
function rbf_encode!(out::AbstractArray{T}, D::AbstractArray{T}, D_min::T, D_max::T, D_count::Integer) where T
    mu = collect(range(D_min, D_max, D_count))
    sigma = (D_max - D_min) / D_count
    D_r = reshape(D, 1, size(D)...)
    mu_r = reshape(mu, D_count, 1, 1, 1)
    @. out = exp(-abs2((D_r - mu_r) / sigma))
    return out
end

"""
    backbone_atoms_with_cb(X::AbstractArray{T, 4})

Compute CB coordinates from N, CA, C (and O).
X shape: (3, 4, N, B)
"""
function backbone_atoms_with_cb(X::AbstractArray{T, 4}) where T
    # Atoms: 1:N, 2:CA, 3:C, 4:O
    N  = X[:, 1, :, :]
    CA = X[:, 2, :, :]
    C  = X[:, 3, :, :]
    O  = X[:, 4, :, :]

    b = CA .- N
    c = C .- CA
    
    cross_bc = rowwise_cross(b, c)

    # Cβ reconstruction: Cb = CB_A·(b×c) + CB_B·b + CB_C·c + CA, matching the reference
    # (dauparas ProteinMPNN) literals exactly. CB_C already carries the negative sign, so all
    # three terms are added.
    CB = @. (T(CB_A) * cross_bc) + (T(CB_B) * b) + (T(CB_C) * c) + CA
    
    return (N=N, CA=CA, C=C, O=O, CB=CB)
end

"""
    coordinate_rbf_features(atoms::NamedTuple, E_idx::AbstractArray{<:Integer, 3}; D_count=16)

Compute RBF features for all 25 atom pairs.
Output: (16*25, K, N, B)
"""
function coordinate_rbf_features(atoms::NamedTuple, E_idx::AbstractArray{<:Integer, 3}; D_count=16)
    K, N, B = size(E_idx)
    
    # 1. Stack all 5 atoms: (3, 5, N, B)
    # atoms: N, CA, C, O, CB
    atoms_stacked = stack([atoms.N, atoms.CA, atoms.C, atoms.O, atoms.CB], dims=2)
    
    # 2. Single Gather: (15, N, B) -> (15, K, N, B) -> (3, 5, K, N, B)
    atoms_flat = reshape(atoms_stacked, 15, N, B)
    atoms_gathered_flat = gather_neighbors(atoms_flat, E_idx)
    atoms_gathered = reshape(atoms_gathered_flat, 3, 5, K, N, B)
    
    # 3. Prepare pairs for vectorized distance calculation
    # RBF_EDGE_PAIRS is a list of (i, j) 1-based indices
    i_indices = [p[1] for p in RBF_EDGE_PAIRS]
    j_indices = [p[2] for p in RBF_EDGE_PAIRS]
    
    # A_atoms: (3, 25, N, B)
    A_atoms = atoms_stacked[:, i_indices, :, :]
    
    # B_neighbors: (3, 25, K, N, B)
    B_neighbors = atoms_gathered[:, j_indices, :, :, :]
    
    # 4. Compute distances for all 25 pairs at once
    # diff: (3, 25, K, N, B)
    diff = reshape(A_atoms, 3, 25, 1, N, B) .- B_neighbors
    dist = dropdims(sqrt.(sum(abs2, diff, dims=1) .+ 1f-6), dims=1) # (25, K, N, B)
    
    # 5. RBF Encode and Reshape: (D_count, 25, K, N, B) -> (D_count * 25, K, N, B)
    rbf_out = rbf_encode(dist, eltype(dist)(2.0), eltype(dist)(22.0), D_count)

    return reshape(rbf_out, D_count * 25, K, N, B)
end

# CPU fused loop: computes every atom-pair distance and its `D_count` RBF encodings in a single
# pass, avoiding the large (3, 25, K, N, B) difference / distance temporaries the generic method
# materialises. The generic method above stays the GPU path (works on any array backend).
function coordinate_rbf_features(atoms::NamedTuple, E_idx::Array{<:Integer, 3}; D_count::Int=16)
    K, N, B = size(E_idx)
    npair = length(RBF_EDGE_PAIRS)
    atomvecs = (atoms.N, atoms.CA, atoms.C, atoms.O, atoms.CB)
    T = eltype(atoms.CA)
    mu = collect(T, range(T(2), T(22), D_count))
    inv_sigma = T(D_count) / (T(22) - T(2))   # 1/sigma, with sigma = (D_max - D_min)/D_count
    eps6 = T(1e-6)
    out = Array{T}(undef, D_count * npair, K, N, B)
    @inbounds for b in 1:B, n in 1:N, k in 1:K
        nbr = E_idx[k, n, b]
        for p in 1:npair
            i, j = RBF_EDGE_PAIRS[p]
            ai = atomvecs[i]
            aj = atomvecs[j]
            dx = ai[1, n, b] - aj[1, nbr, b]
            dy = ai[2, n, b] - aj[2, nbr, b]
            dz = ai[3, n, b] - aj[3, nbr, b]
            d = sqrt(dx * dx + dy * dy + dz * dz + eps6)
            base = (p - 1) * D_count
            for m in 1:D_count
                z = (d - mu[m]) * inv_sigma
                out[base + m, k, n, b] = exp(-z * z)
            end
        end
    end
    return out
end


"""
    positional_buckets(offset_neighbors::AbstractArray{<:Integer, 3}, chain_neighbors::AbstractArray{<:Integer, 3}; max_relative_feature::Integer = 32)

Compute positional buckets for relative residue indices.
Input dimensions: (K, N, B)
"""
function positional_buckets(offset_neighbors::AbstractArray{<:Integer, 3}, chain_neighbors::AbstractArray{<:Integer, 3}; max_relative_feature::Integer = 32)
    mrf = Int(max_relative_feature)
    # offset_neighbors: (K, N, B), chain_neighbors: (K, N, B)
    clipped = clamp.(offset_neighbors .+ mrf, 0, 2 * mrf)
    return clipped .* chain_neighbors .+ (1 .- chain_neighbors) .* (2 * mrf + 1)
end

"""
    positional_onehot(pos_buckets::AbstractArray{<:Integer, 3}, ::Type{T}=Float32; max_relative_feature::Integer = 32) where T

One-hot encoding for positional buckets. Returns array of type `T`
to avoid slow OneHotArray × T matmul in Lux Dense.
Output dimensions: (66, K, N, B)
"""

function positional_onehot(pos_buckets::AbstractArray{<:Integer, 3}, ::Type{T}=Float32; max_relative_feature::Integer = 32) where T
    classes = 2 * Int(max_relative_feature) + 2
    K, N, B = size(pos_buckets)
    # Vectorised one-hot: row `bucket+1` is set. Written as a broadcast comparison (no scalar
    # indexing) so it runs on any backend. `class_ids` are 0-based to match the bucket values.
    class_ids = reshape(0:(classes - 1), classes, 1, 1, 1)
    labels = reshape(pos_buckets, 1, K, N, B)
    return T.(class_ids .== labels)
end

"""
    mask_attend_from_mask(mask::AbstractArray{T, 2}, E_idx::AbstractArray{<:Integer, 3})

Compute the attendance mask from the residue mask.
Input: mask (N, B), E_idx (K, N, B)
Output: (K, N, B)
"""
function mask_attend_from_mask(mask::AbstractArray{Bool, 2}, E_idx::AbstractArray{<:Integer, 3})
    # mask: (N, B), E_idx: (K, N, B)
    # Gather mask values for neighbors: (1, K, N, B)
    mask_neighbors = gather_neighbors(reshape(mask, 1, size(mask)...), E_idx)
    # Final mask: (K, N, B)
    return dropdims(mask_neighbors, dims=1) .& reshape(mask, 1, size(mask)...)
end

"""
    protein_mpnn_features(input::ProteinMPNNInput; k_neighbors::Int=30)

Top-level feature extraction for ProteinMPNN.
"""
function protein_mpnn_features(input, k_neighbors::Int=30)
    # 1. Coordinates: (3, 4, N, B) -> atoms: (N, CA, C, O, CB)
    atoms = backbone_atoms_with_cb(input.X)
    
    # 2. E_idx: (K, N, B) - Nearest neighbors based on CA distances
    E_idx = get_knn_indices(atoms.CA, input.mask, k_neighbors)
    
    # 3. RBF features for all 25 atom pairs
    # rbf_full: (16*25, K, N, B)
    rbf_full = coordinate_rbf_features(atoms, E_idx; D_count=16)
    
    return (atoms=atoms, E_idx=E_idx, rbf_full=rbf_full)
end
