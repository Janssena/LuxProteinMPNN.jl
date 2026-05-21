"""
    EdgeProjection(pos_dim::Int, rbf_dim::Int, out_dim::Int)

Projects positional and RBF features into the edge embedding space.
"""
struct EdgeProjection <: Lux.AbstractLuxContainerLayer{(:pos_proj, :edge_proj, :norm)}
    pos_proj::Lux.Dense
    edge_proj::Lux.Dense
    norm::Lux.LayerNorm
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

    e_concat = cat(e_pos, rbf, dims=1)

    e_emb, st_e = l.edge_proj(e_concat, ps.edge_proj, st.edge_proj)
    e_norm, st_n = l.norm(e_emb, ps.norm, st.norm)

    return e_norm, (pos_proj=st_p, edge_proj=st_e, norm=st_n)
end

# NamedTuple wrapper
(l::EdgeProjection)(inputs::NamedTuple, ps, st) = l(inputs.pos, inputs.rbf, ps, st)
