# ==============================================================================
# State completion
# ==============================================================================

"""
    update_state(model::ProteinMPNN, st, input::ProteinMPNNInput; rng=Random.default_rng())

Return a copy of `st` with all input-derived buffers populated, so the scoring/sampling forward
passes are branch-free and stay on the input's backend:

  * `E_idx`      — k-NN neighbour indices (the host `sortperm` round-trip happens here, once);
  * `order_rank` — decoding-order rank of each node (host scatter → device, once);
  * `epsilon`    — Gumbel noise used by `sample`.

Call this once before `score`/`sample` for full control over the (device-resident) buffers and
the sampling randomness. If you don't, those functions auto-complete a missing state on the first
call and return the completed `st` — reuse it to keep results reproducible.
"""
function update_state(model::ProteinMPNN, st, input::ProteinMPNNInput; rng=Random.default_rng())
    N, B = size(input.mask)
    E_idx = get_knn_indices(backbone_atoms_with_cb(input.X).CA, input.mask, model.k_neighbors)
    order_rank = _order_rank(input.decoding_order, E_idx)
    epsilon = _gumbel_noise(input.X, 21, N, B; rng)
    return merge(st, (; E_idx, order_rank, epsilon))
end

# Auto-complete a state only if it is missing the input-derived buffers (dispatch, no branch in
# the hot path). `get(st, :E_idx, nothing)` is `nothing` for a fresh state, an array once filled.
_ensure_state(model, st, input; kw...) = _ensure_state(model, st, input, get(st, :E_idx, nothing); kw...)
_ensure_state(model, st, input, ::Nothing; kw...) = update_state(model, st, input; kw...)
_ensure_state(model, st, input, ::AbstractArray; kw...) = st

# --- state-building helpers -------------------------------------------------------------------

# Decoding-order rank (inverse permutation): rank[pos, b] = step at which node `pos` is decoded.
# The scatter is a host index op; build on the CPU, then move onto `ref`'s backend.
function _order_rank(order, ref)
    N, B = size(order)
    order_cpu = Array(order)
    rank = zeros(Int, N, B)
    @inbounds for b in 1:B, i in 1:N
        rank[order_cpu[i, b], b] = i
    end
    return _to_device_like(ref, rank)
end

# Gumbel noise -log(-log(U)), sampled on the host then placed on `ref`'s backend.
function _gumbel_noise(ref, nclass::Integer, N::Integer, B::Integer; rng=Random.default_rng(), eps=1.0f-10)
    T = eltype(ref)
    U = rand(rng, T, nclass, N, B)
    g = @. -log(-log(U + T(eps)) + T(eps))
    return _to_device_like(ref, g)
end

# Static causal mask (K, N, B): neighbour is visible iff its decoding rank precedes the centre's,
# and it is a real (attended) neighbour. `decode_step` slices column `t` from this each step.
function _causal_mask(order_rank, E_idx, mask_attend)
    N, B = size(order_rank)
    neighbor_rank = dropdims(gather_neighbors(reshape(order_rank, 1, N, B), E_idx), dims=1)
    return (neighbor_rank .< reshape(order_rank, 1, N, B)) .& mask_attend
end

# Sequence → embedding lookup (avoids OneHotArray × Float32 matmul); device-safe gather.
function _seq_embedding(weight, sequence)
    C = size(weight, 1)
    N, B = size(sequence)
    return reshape(weight[:, vec(sequence)], C, N, B)
end

"""
    score(model::ProteinMPNN, ps, st, input::ProteinMPNNInput)

Log-likelihood (scoring) of a sequence for a fixed backbone. Returns `(logits, st)`, where the
returned `st` is the completed state (reuse it for repeated scoring of the same backbone).
"""
function score(model::ProteinMPNN, ps, st, input::ProteinMPNNInput)
    isnothing(input.sequence) && throw(ArgumentError("input.sequence must be provided for scoring"))
    return model(input, ps, st)
end

# --- sampling per-step helpers ----------------------------------------------------------------

# Each step starts from the encoder nodes. Keep the output of each decoder layer
# for later neighbours at the same depth, reusing these buffers across positions.
function _sampling_inputs(decoder, node, edge, seq, neighbor_idxs, node_mask, causal_mask)
    buffers = ntuple(_ -> zero(node), length(decoder))
    return (; node, edge, seq, neighbor_idxs, node_mask, causal_mask, enc_node=node, buffers)
end

# Optional per-position constraints, dispatched on presence so the loop body has no branches.
_apply_bias(l, ::Nothing, pos, b) = l
_apply_bias(l, bias::AbstractArray, pos, b) = l .+ view(bias, :, pos, b)
_apply_omit(l, ::Nothing, pos, b) = l
_apply_omit(l, omit::AbstractArray, pos, b) = ifelse.(view(omit, :, pos, b), l .- eltype(l)(1e8), l)
_locked_aa(aa, ::Nothing, sequence, pos, b) = aa
_locked_aa(aa, ::AbstractArray, ::Nothing, pos, b) = aa
_locked_aa(aa, chain_mask::AbstractArray, sequence::AbstractArray, pos, b) =
    chain_mask[pos, b] ? aa : sequence[pos, b]

# Select amino acids for the current decoding step and write them (+ embeddings) back.
function _select_and_write!(S_indices, h_S, logits_step, epsilon, W_s, t_pos, temperature,
                            bias_by_res, omit_AA_mask, chain_mask, sequence)
    for b in eachindex(t_pos)
        pos = t_pos[b]
        l = view(logits_step, :, 1, b)
        l = _apply_bias(l, bias_by_res, pos, b)
        l = _apply_omit(l, omit_AA_mask, pos, b)
        # Gumbel-max sampling at temperature T: argmax(logits/T + g), g ~ Gumbel. Scaling the
        # logits (not the sum with the noise) is what makes T actually control sharpness, matching
        # the PyTorch reference `softmax(logits/T)` + multinomial.
        l = l ./ temperature .+ view(epsilon, :, pos, b)
        aa = _locked_aa(argmax(l), chain_mask, sequence, pos, b)
        S_indices[pos, b] = aa
        h_S[:, pos, b] .= view(W_s, :, aa)
    end
    return nothing
end

"""
    sample(model, ps, st, input; temperature=0.1, rng=Random.default_rng(),
           omit_AA_mask=nothing, bias_by_res=nothing, chain_mask=nothing)

Autoregressively sample a sequence for a backbone. The decoding order comes from
`input.decoding_order`; the k-NN graph, decoding ranks and Gumbel noise come from the state
(via `update_state`, or auto-completed on the first call). Returns `(S_indices, st)`.

Optional constraints: `omit_AA_mask` (21, N, B), `bias_by_res` (21, N, B), and `chain_mask`
(N, B); when a position is locked by `chain_mask`, its `input.sequence` identity is kept.
"""
function sample(model::ProteinMPNN, ps, st, input::ProteinMPNNInput;
                temperature=0.1, rng=Random.default_rng(),
                omit_AA_mask=nothing, bias_by_res=nothing, chain_mask=nothing)
    st = _ensure_state(model, st, input; rng)
    E_idx = st.E_idx
    K, N, B = size(E_idx)

    # Features → edge embedding → encoder (identical prep to `score`, including W_e).
    h_E0, st_edge = model.edge_projection(_edge_inputs(model, input, E_idx), ps.edge_projection, st.edge_projection)
    h_E0, st_we = model.W_e(h_E0, ps.W_e, st.W_e)
    mask_attend = mask_attend_from_mask(input.mask, E_idx)
    C_node = size(ps.W_s.weight, 1)
    h_V0 = _zeros_like(h_E0, eltype(h_E0), C_node, N, B)
    (h_V_enc, h_E_enc, _, _, _), st_enc = model.encoder(
        (; node=h_V0, edge=h_E0, neighbor_idxs=E_idx, node_mask=input.mask, attn_mask=mask_attend),
        ps.encoder, st.encoder
    )

    # Static causal mask from decoding ranks; `decode_step` slices column t each step (no per-step
    # neighbour gather of a running decoded-mask, so sampling is O(N) not O(N^2) in the mask).
    mask_bw = _causal_mask(st.order_rank, E_idx, mask_attend)

    order = Array(input.decoding_order)     # host loop control
    temp = eltype(h_E0)(temperature)
    S_indices = zeros(Int, N, B)            # output bookkeeping stays on the host
    h_S = _zeros_like(h_V_enc, eltype(h_V_enc), C_node, N, B)
    dec_in = _sampling_inputs(model.decoder, h_V_enc, h_E_enc, h_S, E_idx, input.mask, mask_bw)
    st_dec, st_out = st.decoder, st.W_out

    for i in 1:N
        t_pos = order[i, :]
        dec_out, st_dec = model.decoder((; dec_in..., t=t_pos), ps.decoder, st_dec)
        h_V = dec_out.node

        t_global = t_pos .+ (0:(B - 1)) .* N
        h_V_pos = reshape(reshape(h_V, C_node, N * B)[:, t_global], C_node, 1, B)
        logits_step, st_out = model.W_out(h_V_pos, ps.W_out, st_out)   # (21, 1, B)

        _select_and_write!(S_indices, h_S, logits_step, st.epsilon, ps.W_s.weight, t_pos, temp,
                           bias_by_res, omit_AA_mask, chain_mask, input.sequence)
    end

    new_st = merge(st, (edge_projection=st_edge, W_e=st_we, encoder=st_enc, decoder=st_dec, W_out=st_out))
    return S_indices, new_st
end

# --- tied-sampling helpers --------------------------------------------------------------------

# Group a decoding order into tied groups: positions in a user tied-group are decoded together,
# everything else is a singleton. Pure host bookkeeping (runs once).
function _tied_groups(driver_order, tied_positions; ordered_ties=false)
    tied = tied_positions === nothing ? Vector{Int}[] : tied_positions
    groups = Vector{Int}[]
    seen = falses(length(driver_order))
    if ordered_ties
        # Check the supplied groups before traversal can skip a repeated position.
        for grp in tied, pos in grp
            seen[pos] && throw(ArgumentError("ordered ties require each position to appear at most once"))
            seen[pos] = true
        end
        fill!(seen, false)
    end
    for pos in driver_order
        seen[pos] && continue
        grp = _find_tied_group(pos, tied)
        push!(groups, grp)
        for p in grp
            seen[p] = true
        end
    end
    return groups
end
function _find_tied_group(pos, tied)
    idx = findfirst(g -> pos in g, tied)
    return idx === nothing ? [pos] : tied[idx]
end

# Equal ranks hide peers. A distinct rank per step exposes earlier members' hidden states.
function _group_rank(groups, N, B; ordered_ties=false)
    rank = zeros(Int, N, B)
    step = 0
    for (g, grp) in enumerate(groups), pos in grp
        step += 1
        @views rank[pos, :] .= ordered_ties ? step : g
    end
    return rank
end

# Accumulate a position's (constrained) logits into the group's pooled average.
function _accumulate_pooled!(pooled, step_logits, bias_by_res, omit_AA_mask, pos, gsize)
    for b in axes(pooled, 2)
        l = view(step_logits, :, 1, b)
        l = _apply_bias(l, bias_by_res, pos, b)
        l = _apply_omit(l, omit_AA_mask, pos, b)
        @views pooled[:, b] .+= l ./ gsize
    end
    return nothing
end

# Pick one amino acid from the pooled logits (driver's noise) and write it to every group member.
function _select_group!(S_indices, h_S, pooled, epsilon, W_s, group, driver, temperature, chain_mask, sequence)
    for b in axes(pooled, 2)
        gl = view(pooled, :, b) ./ temperature .+ view(epsilon, :, driver, b)
        aa = _locked_aa(argmax(gl), chain_mask, sequence, driver, b)
        for pos in group
            S_indices[pos, b] = aa
            h_S[:, pos, b] .= view(W_s, :, aa)
        end
    end
    return nothing
end

"""
    tied_sample(model, ps, st, input; tied_positions=nothing, ordered_ties=false, temperature=0.1,
                rng=Random.default_rng(), omit_AA_mask=nothing, bias_by_res=nothing, chain_mask=nothing)

Autoregressive sampling with tied positions, enforcing identical residues across symmetric chains
(homo-oligomer design). By default, group members cannot use one another's decoder states.
With `ordered_ties=true`, later members can use earlier members' decoder states in the listed order.
List each position at most once. The group's sequence embeddings stay hidden until its
logits have been averaged and one amino acid chosen for all members. Shares the state-complete
convention and prep (incl. `W_e`) with `sample`. Returns `(S_indices, st)`.
"""
function tied_sample(model::ProteinMPNN, ps, st, input::ProteinMPNNInput;
                     tied_positions::Union{Nothing,Vector{Vector{Int}}}=nothing,
                     ordered_ties::Bool=false,
                     temperature=0.1, rng=Random.default_rng(),
                     omit_AA_mask=nothing, bias_by_res=nothing, chain_mask=nothing)
    # The first batch element determines group order for the whole batch.
    groups = _tied_groups(Array(input.decoding_order)[:, 1], tied_positions; ordered_ties)
    st = _ensure_state(model, st, input; rng)
    E_idx = st.E_idx
    K, N, B = size(E_idx)

    # Features → edge embedding → encoder (identical prep to `sample`, including W_e).
    h_E0, st_edge = model.edge_projection(_edge_inputs(model, input, E_idx), ps.edge_projection, st.edge_projection)
    h_E0, st_we = model.W_e(h_E0, ps.W_e, st.W_e)
    mask_attend = mask_attend_from_mask(input.mask, E_idx)
    C_node = size(ps.W_s.weight, 1)
    h_V0 = _zeros_like(h_E0, eltype(h_E0), C_node, N, B)
    (h_V_enc, h_E_enc, _, _, _), st_enc = model.encoder(
        (; node=h_V0, edge=h_E0, neighbor_idxs=E_idx, node_mask=input.mask, attn_mask=mask_attend),
        ps.encoder, st.encoder
    )

    ranks = _group_rank(groups, N, B; ordered_ties)
    mask_bw = _causal_mask(_to_device_like(E_idx, ranks), E_idx, mask_attend)

    temp = eltype(h_E0)(temperature)
    S_indices = zeros(Int, N, B)
    h_S = _zeros_like(h_V_enc, eltype(h_V_enc), C_node, N, B)
    dec_in = _sampling_inputs(model.decoder, h_V_enc, h_E_enc, h_S, E_idx, input.mask, mask_bw)
    st_dec, st_out = st.decoder, st.W_out

    for group in groups
        pooled = _zeros_like(h_V_enc, eltype(h_V_enc), 21, B)
        for pos in group
            t_pos = fill(pos, B)
            dec_out, st_dec = model.decoder((; dec_in..., t=t_pos), ps.decoder, st_dec)
            h_V = dec_out.node
            t_global = t_pos .+ (0:(B - 1)) .* N
            h_V_pos = reshape(reshape(h_V, C_node, N * B)[:, t_global], C_node, 1, B)
            step_logits, st_out = model.W_out(h_V_pos, ps.W_out, st_out)
            _accumulate_pooled!(pooled, step_logits, bias_by_res, omit_AA_mask, pos, length(group))
        end
        _select_group!(S_indices, h_S, pooled, st.epsilon, ps.W_s.weight, group, group[1], temp, chain_mask, input.sequence)
    end

    new_st = merge(st, (edge_projection=st_edge, W_e=st_we, encoder=st_enc, decoder=st_dec, W_out=st_out))
    return S_indices, new_st
end


# Helper for multinomial sampling
struct Categorical{T<:AbstractVector}
    p::T
end
function Random.rand(rng::Random.AbstractRNG, c::Categorical)
    r = rand(rng)
    cp = 0.0
    for (i, p) in enumerate(c.p)
        cp += p
        if r <= cp
            return i
        end
    end
    return length(c.p)
end

"""
    unconditional_logits(model::ProteinMPNN, ps, st, input::ProteinMPNNInput)

Unconditional per-position amino-acid **logits** `(21, N, B)` for `P(s_i | Backbone)`, computed by
zeroing the sequence embeddings and evaluating a single forward pass. Returns `(logits, st)`.
Use [`unconditional_probs`](@ref) for normalised probabilities.
"""
function unconditional_logits(model::ProteinMPNN, ps, st, input::ProteinMPNNInput)
    # 1. Extract & encode backbone
    E_idx = get_knn_indices(backbone_atoms_with_cb(input.X).CA, input.mask, model.k_neighbors)
    K, N, B = size(E_idx)
    h_E0, st_edge = model.edge_projection(_edge_inputs(model, input, E_idx), ps.edge_projection, st.edge_projection)
    h_E0, st_we = model.W_e(h_E0, ps.W_e, st.W_e)   # final edge projection (matches score/sample forward)

    mask_attend = mask_attend_from_mask(input.mask, E_idx)
    C_node = size(ps.W_s.weight, 1)
    h_V0 = zeros(eltype(h_E0), C_node, N, B)
    
    (h_V_enc, h_E_enc, _, _, _), st_enc = model.encoder(
        (; node=h_V0, edge=h_E0, neighbor_idxs=E_idx, node_mask=input.mask, attn_mask=mask_attend),
        ps.encoder, st.encoder
    )
    
    # 2. Unconditional Sequence & Causal Mask (all zeros)
    h_S = zeros(eltype(h_V_enc), C_node, N, B)
    mask_bw = falses(K, N, B) # Nothing is decoded yet
    
    # 3. Single parallel forward pass through decoder
    (h_V_dec, _, _, _, _, _, _), st_dec = model.decoder(
        (; node=h_V_enc, edge=h_E_enc, seq=h_S, neighbor_idxs=E_idx, node_mask=input.mask, causal_mask=mask_bw),
        ps.decoder, st.decoder
    )
    
    # 4. Expose logits
    logits, st_out = model.W_out(h_V_dec, ps.W_out, st.W_out)
    
    new_st = merge(st, (edge_projection=st_edge, W_e=st_we, encoder=st_enc, decoder=st_dec, W_out=st_out))
    return logits, new_st
end

"""
    conditional_logits(model::ProteinMPNN, ps, st, input::ProteinMPNNInput; decoding_order=nothing)

Conditional per-position amino-acid **logits** `(21, N, B)` for `P(s_i | s_{<i}, Backbone)` along a
given `decoding_order` (sequential by default), via a single parallel forward pass with causal
masking. Returns `(logits, st)`. Use [`conditional_probs`](@ref) for normalised probabilities.
"""
function conditional_logits(model::ProteinMPNN, ps, st, input::ProteinMPNNInput; decoding_order=nothing)
    input.sequence === nothing && throw(ArgumentError("input.sequence must be provided for conditional logits"))
    
    # 1. Extract & encode backbone
    E_idx = get_knn_indices(backbone_atoms_with_cb(input.X).CA, input.mask, model.k_neighbors)
    K, N, B = size(E_idx)
    h_E0, st_edge = model.edge_projection(_edge_inputs(model, input, E_idx), ps.edge_projection, st.edge_projection)
    h_E0, st_we = model.W_e(h_E0, ps.W_e, st.W_e)   # final edge projection (matches score/sample forward)

    mask_attend = mask_attend_from_mask(input.mask, E_idx)
    C_node = size(ps.W_s.weight, 1)
    h_V0 = zeros(eltype(h_E0), C_node, N, B)
    
    (h_V_enc, h_E_enc, _, _, _), st_enc = model.encoder(
        (; node=h_V0, edge=h_E0, neighbor_idxs=E_idx, node_mask=input.mask, attn_mask=mask_attend),
        ps.encoder, st.encoder
    )
    
    # 2. Decode order setup
    if decoding_order === nothing
        decoding_order = stack([collect(1:N) for _ in 1:B], dims=2) # default sequential
    end
    
    # Compute decoding times for causal mask construction
    decoding_time = zeros(Int, N, B)
    for b in 1:B
        for t in 1:N
            pos = decoding_order[t, b]
            decoding_time[pos, b] = t
        end
    end
    
    # 3. Causal Mask construction (neighbor_time < current_time)
    time_neighbors = dropdims(gather_neighbors(reshape(decoding_time, 1, N, B), E_idx), dims=1)
    mask_bw = (time_neighbors .< reshape(decoding_time, 1, N, B)) .& mask_attend
    
    # 4. Sequence Embeddings — direct lookup
    h_S = ps.W_s.weight[:, vec(input.sequence)]
    h_S = reshape(h_S, size(ps.W_s.weight, 1), size(input.sequence)...)
    st_s = st.W_s
    
    # 5. Parallel forward decoder pass
    (h_V_dec, _, _, _, _, _, _), st_dec = model.decoder(
        (; node=h_V_enc, edge=h_E_enc, seq=h_S, neighbor_idxs=E_idx, node_mask=input.mask, causal_mask=mask_bw),
        ps.decoder, st.decoder
    )
    
    # 6. Compute logits
    logits, st_out = model.W_out(h_V_dec, ps.W_out, st.W_out)
    
    new_st = merge(st, (edge_projection=st_edge, W_e=st_we, encoder=st_enc, W_s=st_s, decoder=st_dec, W_out=st_out))
    return logits, new_st
end

"""
    unconditional_probs(model::ProteinMPNN, ps, st, input::ProteinMPNNInput)

Unconditional per-position amino-acid **probabilities** `(21, N, B)` for `P(s_i | Backbone)` — a
softmax over the amino-acid axis of [`unconditional_logits`](@ref). Returns `(probs, st)`.
"""
function unconditional_probs(model::ProteinMPNN, ps, st, input::ProteinMPNNInput)
    logits, new_st = unconditional_logits(model, ps, st, input)
    return Lux.softmax(logits; dims=1), new_st
end

"""
    conditional_probs(model::ProteinMPNN, ps, st, input::ProteinMPNNInput; decoding_order=nothing)

Conditional per-position amino-acid **probabilities** `(21, N, B)` for `P(s_i | s_{<i}, Backbone)` —
a softmax over the amino-acid axis of [`conditional_logits`](@ref). Returns `(probs, st)`.
"""
function conditional_probs(model::ProteinMPNN, ps, st, input::ProteinMPNNInput; decoding_order=nothing)
    logits, new_st = conditional_logits(model, ps, st, input; decoding_order)
    return Lux.softmax(logits; dims=1), new_st
end

