"""
    EdgeProjection(pos_dim::Int, rbf_dim::Int, out_dim::Int)

Projects positional and RBF features into the edge embedding space.
"""
# Parametric fields (P, E, NT) so field access is concretely typed — non-parametric `::Lux.Dense`
# fields are UnionAll-typed and make the forward pass type-unstable.
struct EdgeProjection{P, E, NT} <: Lux.AbstractLuxContainerLayer{(:pos_proj, :edge_proj, :norm)}
    pos_proj::P
    edge_proj::E
    norm::NT
end

function EdgeProjection(pos_dim::Int, rbf_dim::Int, out_dim::Int; hidden_dim::Int=16)
    return EdgeProjection(
        Lux.Dense(pos_dim => hidden_dim),
        Lux.Dense(hidden_dim + rbf_dim => out_dim, use_bias=false),
        Lux.LayerNorm((out_dim, 1, 1); dims=1)
    )
end

# Core: positional args
function (l::EdgeProjection)(pos, rbf, ps, st)
    # pos: (pos_dim, K, N, B)
    # rbf: (rbf_dim, K, N, B)

    e_pos, st_p = l.pos_proj(pos, ps.pos_proj, st.pos_proj)

    # `edge_proj` is a bias-free linear layer applied to `[e_pos; rbf]`. Rather than materialise the
    # concatenation (a ~10MB copy at N=200 that dominated this layer), split its weight
    # `W = [W_pos | W_rbf]` and accumulate two matmuls: `W·[e_pos; rbf] = W_pos·e_pos + W_rbf·rbf`.
    # Column views of `W` are contiguous (BLAS/CUBLAS gemm without a copy) and `mul!` accumulates in
    # place, so no large temporary is allocated. Works on any backend (views + `mul!`).
    hid = size(e_pos, 1)
    W = ps.edge_proj.weight
    rest = Base.tail(size(e_pos))                       # (K, N, B) — type-stable tail
    M = prod(rest)
    e_emb2 = view(W, :, hid + 1:size(W, 2)) * reshape(rbf, size(rbf, 1), M)   # W_rbf · rbf
    mul!(e_emb2, view(W, :, 1:hid), reshape(e_pos, hid, M), true, true)       # += W_pos · e_pos
    e_emb = reshape(e_emb2, size(W, 1), rest...)

    e_norm, st_n = l.norm(e_emb, ps.norm, st.norm)

    return e_norm, (pos_proj=st_p, edge_proj=st.edge_proj, norm=st_n)
end

# NamedTuple wrapper
(l::EdgeProjection)(inputs::NamedTuple, ps, st) = l(inputs.pos, inputs.rbf, ps, st)
