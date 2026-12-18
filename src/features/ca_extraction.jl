# CA-only edge features, ported from ProteinMPNN's `CA_ProteinFeatures` (dauparas/ProteinMPNN).
# The CA model sees only Cα coordinates and builds a 167-dim edge input:
#   16 (positional)  +  16*9 (RBFs over 9 Cα-triplet atom pairs)  +  7 (coarse orientation).
# This file produces the RBF (144) + orientation (7) = 151-dim block; the positional 66→16 part is
# shared with the vanilla model (`get_positional_features` + `EdgeProjection.pos_proj`).
#
# All operations run per batch element with explicit loops (correctness-first; feature extraction
# is not the hot path). Layout: Cα `(3, N, B)`, `E_idx (K, N, B)`, outputs `(C, K, N, B)`.

@inline function _cross3(a, b)
    return (a[2] * b[3] - a[3] * b[2],
            a[3] * b[1] - a[1] * b[3],
            a[1] * b[2] - a[2] * b[1])
end

@inline function _norm3(v, eps)
    n = sqrt(v[1]^2 + v[2]^2 + v[3]^2)
    d = max(n, eps)
    return (v[1] / d, v[2] / d, v[3] / d)
end

# Quaternion of a 3×3 rotation matrix `R`, matching `CA_ProteinFeatures._quaternions`.
@inline function _quaternion(R, eps)
    Rxx = R[1, 1]; Ryy = R[2, 2]; Rzz = R[3, 3]
    m1 = 0.5f0 * sqrt(abs(1f0 + Rxx - Ryy - Rzz))
    m2 = 0.5f0 * sqrt(abs(1f0 - Rxx + Ryy - Rzz))
    m3 = 0.5f0 * sqrt(abs(1f0 - Rxx - Ryy + Rzz))
    x = sign(R[3, 2] - R[2, 3]) * m1
    y = sign(R[1, 3] - R[3, 1]) * m2
    z = sign(R[2, 1] - R[1, 2]) * m3
    # Near a half turn, 1 + tr(R) nearly cancels. Accumulate in Float64 before rounding.
    trace_plus_one = oftype(m1, 1.0 + Rxx + Ryy + Rzz)
    w = sqrt(max(0f0, trace_plus_one)) / 2f0
    return _norm4((x, y, z, w), eps)
end

@inline function _norm4(q, eps)
    n = sqrt(q[1]^2 + q[2]^2 + q[3]^2 + q[4]^2)
    d = max(n, eps)
    return (q[1] / d, q[2] / d, q[3] / d, q[4] / d)
end

"""
    ca_orientation_features(Ca, E_idx) -> (7, K, N, B)

Per-edge coarse orientation features `[dU(3); quaternion(4)]` from Cα coordinates, matching
`CA_ProteinFeatures._orientations_coarse`. Local frames are built from Cα bond directions (with the
3.6–4.0 Å chain-jump mask) and, for each edge, the neighbour is expressed in the node's frame
(`dU`) together with the relative rotation quaternion (`Q`).
"""
function ca_orientation_features(Ca::AbstractArray{T, 3}, E_idx::AbstractArray{<:Integer, 3}) where {T}
    _, N, B = size(Ca)
    K = size(E_idx, 1)
    eps = T(1f-12)
    out = zeros(T, 7, K, N, B)
    for b in 1:B
        # Bond directions U[:, i] = normalize(Ca[i+1] - Ca[i]); zeroed outside the 3.6–4.0 Å band.
        U = zeros(T, 3, max(N - 1, 0))
        @inbounds for i in 1:N-1
            d = (Ca[1, i+1, b] - Ca[1, i, b], Ca[2, i+1, b] - Ca[2, i, b], Ca[3, i+1, b] - Ca[3, i, b])
            nd = sqrt(d[1]^2 + d[2]^2 + d[3]^2)
            if (T(3.6) < nd) & (nd < T(4.0))
                U[1, i] = d[1] / nd; U[2, i] = d[2] / nd; U[3, i] = d[3] / nd
            end
        end
        # Local frames F[:, :, n] (rows = [o_1; n_2; o_1×n_2]); zero-padded at n = 1, N-1, N.
        F = zeros(T, 3, 3, N)
        @inbounds for i in 1:N-3
            u2 = (U[1, i], U[2, i], U[3, i])
            u1 = (U[1, i+1], U[2, i+1], U[3, i+1])
            o1 = _norm3((u2[1] - u1[1], u2[2] - u1[2], u2[3] - u1[3]), eps)
            n2 = _norm3(_cross3(u2, u1), eps)
            c = _cross3(o1, n2)
            n = i + 1  # F.pad((1,2)) shifts frame i (1-based) to node i+1
            F[1, 1, n] = o1[1]; F[1, 2, n] = o1[2]; F[1, 3, n] = o1[3]
            F[2, 1, n] = n2[1]; F[2, 2, n] = n2[2]; F[2, 3, n] = n2[3]
            F[3, 1, n] = c[1];  F[3, 2, n] = c[2];  F[3, 3, n] = c[3]
        end
        R = Matrix{T}(undef, 3, 3)   # reused per-edge scratch for Fₙᵀ Fₘ
        @inbounds for n in 1:N
            for k in 1:K
                m = Int(E_idx[k, n, b])
                dx = (Ca[1, m, b] - Ca[1, n, b], Ca[2, m, b] - Ca[2, n, b], Ca[3, m, b] - Ca[3, n, b])
                # dU = F_n · dx  (project the neighbour offset onto the node frame axes), normalized.
                du = (F[1, 1, n] * dx[1] + F[1, 2, n] * dx[2] + F[1, 3, n] * dx[3],
                      F[2, 1, n] * dx[1] + F[2, 2, n] * dx[2] + F[2, 3, n] * dx[3],
                      F[3, 1, n] * dx[1] + F[3, 2, n] * dx[2] + F[3, 3, n] * dx[3])
                du = _norm3(du, eps)
                # R = F_nᵀ F_m  (relative rotation of the two frames) → quaternion.
                for i in 1:3, j in 1:3
                    R[i, j] = F[1, i, n] * F[1, j, m] + F[2, i, n] * F[2, j, m] + F[3, i, n] * F[3, j, m]
                end
                q = _quaternion(R, eps)
                out[1, k, n, b] = du[1]; out[2, k, n, b] = du[2]; out[3, k, n, b] = du[3]
                out[4, k, n, b] = q[1];  out[5, k, n, b] = q[2];  out[6, k, n, b] = q[3]; out[7, k, n, b] = q[4]
            end
        end
    end
    return out
end

# Per-edge Cα-pair distance: D[k, n, b] = ||A[:, n, b] - B[:, E_idx[k,n,b], b]|| (matches `_get_rbf`).
function _ca_pair_dist(A::AbstractArray{T, 3}, Bc::AbstractArray{T, 3}, E_idx::AbstractArray{<:Integer, 3}) where {T}
    _, N, B = size(A)
    K = size(E_idx, 1)
    D = Array{T}(undef, K, N, B)
    @inbounds for b in 1:B, n in 1:N, k in 1:K
        m = Int(E_idx[k, n, b])
        d1 = A[1, n, b] - Bc[1, m, b]; d2 = A[2, n, b] - Bc[2, m, b]; d3 = A[3, n, b] - Bc[3, m, b]
        D[k, n, b] = sqrt(d1 * d1 + d2 * d2 + d3 * d3 + T(1f-6))
    end
    return D
end

"""
    ca_rbf_features(Ca, E_idx) -> (144, K, N, B)

The nine Cα-triplet RBF blocks of `CA_ProteinFeatures.forward`, concatenated along the feature
dimension in the reference order. `Ca0[n] = Ca[n-1]` and `Ca2[n] = Ca[n+1]` (zero at the ends).
"""
function ca_rbf_features(Ca::AbstractArray{T, 3}, E_idx::AbstractArray{<:Integer, 3}) where {T}
    _, N, B = size(Ca)
    K = size(E_idx, 1)
    Ca0 = zeros(T, 3, N, B); Ca2 = zeros(T, 3, N, B)
    @inbounds Ca0[:, 2:N, :] .= @view Ca[:, 1:N-1, :]   # previous residue's Cα
    @inbounds Ca2[:, 1:N-1, :] .= @view Ca[:, 2:N, :]   # next residue's Cα
    pairs = ((Ca, Ca), (Ca0, Ca0), (Ca2, Ca2), (Ca0, Ca), (Ca0, Ca2),
             (Ca, Ca0), (Ca, Ca2), (Ca2, Ca0), (Ca2, Ca))
    out = Array{T}(undef, 144, K, N, B)
    for (p, (A, Bc)) in enumerate(pairs)
        D = _ca_pair_dist(A, Bc, E_idx)
        out[(p-1)*16+1:p*16, :, :, :] .= rbf_encode(D, T(2), T(22), 16)
    end
    return out
end

_ca_features_host(Ca, E_idx) =
    vcat_features(ca_rbf_features(Ca, E_idx), ca_orientation_features(Ca, E_idx))

"""
    ca_coordinate_features(Ca, E_idx) -> (151, K, N, B)

Full CA-only RBF + orientation edge block `[RBF(144); orientation(7)]`, i.e. everything the
`EdgeProjection` consumes besides the shared positional features.

The orientation geometry uses scalar indexing, which cannot run on a GPU array — so, following the
same host round-trip as [`get_knn_indices`](@ref), the block is computed on host copies and moved
back to the input's device with `_to_device_like`. A CPU `Array` fast path skips the copy. All the
internal `zeros`/`undef` allocations therefore always operate on host arrays.
"""
ca_coordinate_features(Ca::Array{T, 3}, E_idx::Array{<:Integer, 3}) where {T} =
    _ca_features_host(Ca, E_idx)                                    # CPU: compute in place
function ca_coordinate_features(Ca::AbstractArray{T, 3}, E_idx::AbstractArray{<:Integer, 3}) where {T}
    out = _ca_features_host(Array(Ca), Array(E_idx))               # GPU: host copies → device result
    return _to_device_like(Ca, out)
end
