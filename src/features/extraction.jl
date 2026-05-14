module Features

using LinearAlgebra
using Statistics
using OneHotArrays
using ..NNOps

const RBF_EDGE_PAIRS = [
    (2, 2), (1, 1), (3, 3), (4, 4), (5, 5),
    (2, 1), (2, 3), (2, 4), (2, 5), (1, 3),
    (1, 4), (1, 5), (5, 3), (5, 4), (4, 3),
    (1, 2), (3, 2), (4, 2), (5, 2), (3, 1),
    (4, 1), (5, 1), (3, 5), (4, 5), (3, 4),
]

"""
    rbf_encode(D::AbstractArray{T}; D_min=2.0f0, D_max=22.0f0, D_count=16)

Radial Basis Function encoding for distances.
Output dimension: (D_count, ...)
"""
function rbf_encode(D::AbstractArray{T}; D_min=2.0f0, D_max=22.0f0, D_count=16) where T
    D_mu = collect(LinRange(T(D_min), T(D_max), D_count))
    D_sigma = T(D_max - D_min) / T(D_count)
    
    # Reshape D to (1, ...) and D_mu to (D_count, 1, ...) for broadcasting
    D_reshaped = reshape(D, 1, size(D)...)
    D_mu_reshaped = reshape(D_mu, D_count, ntuple(_ -> 1, ndims(D))...)
    
    x = (D_reshaped .- D_mu_reshaped) ./ D_sigma
    return exp.(-(x .* x))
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
    
    cross_bc = NNOps.rowwise_cross(b, c)
    
    CB = (-0.58273431f0 .* cross_bc) .+ (0.56802827f0 .* b) .- (0.54067466f0 .* c) .+ CA
    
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
    atoms_gathered_flat = NNOps.gather_neighbors(atoms_flat, E_idx)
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
    rbf_out = rbf_encode(dist; D_count=D_count)
    
    return reshape(rbf_out, D_count * 25, K, N, B)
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
    positional_onehot(pos_buckets::AbstractArray{<:Integer, 3}; max_relative_feature::Integer = 32)

One-hot encoding for positional buckets.
Output dimensions: (66, K, N, B)
"""

function positional_onehot(pos_buckets::AbstractArray{<:Integer, 3}; max_relative_feature::Integer = 32)
    classes = 2 * Int(max_relative_feature) + 2
    # Output: OneHotArray(classes, K, N, B)
    return OneHotArray(pos_buckets .+ 1, classes)
end

"""
    mask_attend_from_mask(mask::AbstractArray{T, 2}, E_idx::AbstractArray{<:Integer, 3})

Compute the attendance mask from the residue mask.
Input: mask (N, B), E_idx (K, N, B)
Output: (K, N, B)
"""
function mask_attend_from_mask(mask::AbstractArray{T, 2}, E_idx::AbstractArray{<:Integer, 3}) where T
    # mask: (N, B), E_idx: (K, N, B)
    # Gather mask values for neighbors: (1, K, N, B)
    mask_neighbors = NNOps.gather_neighbors(reshape(mask, 1, size(mask)...), E_idx)
    # Final mask: (K, N, B)
    return dropdims(mask_neighbors, dims=1) .* reshape(mask, 1, size(mask)...)
end

"""
    protein_mpnn_features(input::ProteinMPNNInput; k_neighbors::Int=30)

Top-level feature extraction for ProteinMPNN.
"""
function protein_mpnn_features(input, k_neighbors::Int=30)
    # 1. Coordinates: (3, 4, N, B) -> atoms: (N, CA, C, O, CB)
    atoms = backbone_atoms_with_cb(input.X)
    
    # 2. E_idx: (K, N, B) - Nearest neighbors based on CA distances
    E_idx = NNOps.get_knn_indices(atoms.CA, input.mask, k_neighbors)
    
    # 3. RBF features for all 25 atom pairs
    # rbf_full: (16*25, K, N, B)
    rbf_full = coordinate_rbf_features(atoms, E_idx; D_count=16)
    
    return (atoms=atoms, E_idx=E_idx, rbf_full=rbf_full)
end

end # module
