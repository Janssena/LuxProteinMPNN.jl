"""
    score(model::ProteinMPNN, ps, st, input::ProteinMPNNInput)

Calculate the log-likelihood (scoring) of a given sequence for a fixed backbone.
Returns the logits and the cross-entropy loss.
"""
function score(model::ProteinMPNN, ps, st, input::ProteinMPNNInput)
    # Check if S is provided
    isnothing(input.sequence) && throw(ArgumentError("input.sequence must be provided for scoring"))
    
    # Run forward pass (model forward already implements scoring logic when S is present)
    logits, st_new = model(input, ps, st)
    
    return logits, st_new
end

"""
    sample(model::ProteinMPNN, ps, st, input::ProteinMPNNInput; 
           temperature=0.1, decoding_order=nothing, rng=Random.default_rng(),
           omit_AA_mask=nothing, bias_by_res=nothing, chain_mask=nothing)

Perform autoregressive sampling to generate a new sequence for a given backbone.
Supports optional constraints: omit_AA_mask (21, N, B), bias_by_res (21, N, B), and chain_mask (N, B).
"""
function sample(model::ProteinMPNN, ps, st, input::ProteinMPNNInput; 
                temperature=0.1, decoding_order=nothing, rng=Random.default_rng(),
                omit_AA_mask=nothing, bias_by_res=nothing, chain_mask=nothing, gumbel_epsilon=1f-10)
    
    # 1. Feature Extraction & Encoding (Constant across sampling steps)
    atoms = backbone_atoms_with_cb(input.X)
    E_idx = get_knn_indices(atoms.CA, input.mask, model.k_neighbors)
    rbf_full = coordinate_rbf_features(atoms, E_idx; D_count=16)
    
    K, N, B = size(E_idx)
    pos_onehot = get_positional_features(input.residue_idx, input.chain_idx, E_idx)
    
    h_E0, st_edge = model.edge_projection((; pos=pos_onehot, rbf=rbf_full), ps.edge_projection, st.edge_projection)
    
    mask_attend = mask_attend_from_mask(input.mask, E_idx)
    C_node = size(ps.W_s.weight, 1)
    h_V0 = zeros(eltype(h_E0), C_node, N, B)
    
    (h_V_enc, h_E_enc, _, _, _), st_enc = model.encoder(
        (; node=h_V0, edge=h_E0, neighbor_idxs=E_idx, node_mask=input.mask, attn_mask=mask_attend),
        ps.encoder, st.encoder
    )
    
    # 2. Noise (epsilon)
    if st.epsilon === nothing || size(st.epsilon) != (21, N, B)
        # Gumbel noise: -log(-log(U))
        T = eltype(h_E0)
        U = rand(rng, T, 21, N, B)
        eps = @. -log(-log(U + T(gumbel_epsilon)) + T(gumbel_epsilon))
        st = merge(st, (epsilon = eps,))
    end
    
    # 3. Autoregressive Decoding
    if decoding_order === nothing
        decoding_order = stack([Random.shuffle(rng, 1:N) for _ in 1:B], dims=2) # (N, B)
    end
    
    S_indices = zeros(Int, N, B)
    h_S = zeros(eltype(h_V_enc), C_node, N, B)
    decoded_mask = falses(N, B)
    batch_indices = 1:B
    
    # Track internal states
    st_s = st.W_s
    st_dec = st.decoder
    st_out = st.W_out
    
    # Initial decoder state
    h_V = h_V_enc
    h_E = h_E_enc
    
    for i in 1:N
        # Current positions across batch: (B,)
        t_pos = decoding_order[i, :]
        
        # Update mask_bw: (K, N, B)
        # mask_bw[k, n, b] = true if neighbor E_idx[k, n, b] is already decoded
        mask_bw = gather_neighbors(reshape(decoded_mask, 1, N, B), E_idx)
        mask_bw = dropdims(mask_bw, dims=1) .& mask_attend
        
        # Decoder pass (Optimized O(N) step) — pass h_V_enc for encoder V mixing
        (h_V, _, _, _, _, _, _), st_dec = decode_step(model.decoder,
            (; node=h_V, edge=h_E, seq=h_S, neighbor_idxs=E_idx, node_mask=input.mask, causal_mask=mask_bw, enc_node=h_V_enc),
            ps.decoder, st_dec, t_pos
        )
        
        # Compute W_out only for selected position(s) — avoids (21, N, B) allocation
        C_node = size(h_V, 1)
        h_V_pos = Array{eltype(h_V)}(undef, C_node, 1, B)
        @inbounds for b in 1:B
            pos = t_pos[b]
            for c in 1:C_node
                h_V_pos[c, 1, b] = h_V[c, pos, b]
            end
        end
        logits_step, st_out = model.W_out(h_V_pos, ps.W_out, st_out)  # (21, 1, B)
        
        for b in 1:B
            pos = t_pos[b]
            
            step_logits = logits_step[:, 1, b]
            
            if bias_by_res !== nothing
                step_logits = step_logits .+ bias_by_res[:, pos, b]
            end
            
            if omit_AA_mask !== nothing
                mask_view = @view omit_AA_mask[:, pos, b]
                @. step_logits = ifelse(mask_view, step_logits - T(1e8), step_logits)
            end
            
            l = (step_logits .+ st.epsilon[:, pos, b]) ./ temperature
            
            aa_idx = argmax(l)
            
            if chain_mask !== nothing && input.sequence !== nothing
                if !chain_mask[pos, b]
                    aa_idx = input.sequence[pos, b]
                end
            end
            
            S_indices[pos, b] = aa_idx
            decoded_mask[pos, b] = true
            
            h_s_val = ps.W_s.weight[:, aa_idx]
            h_S[:, pos, b] .= h_s_val
        end
    end
    
    new_st = merge(st, (edge_projection=st_edge, encoder=st_enc, W_s=st_s, decoder=st_dec, W_out=st_out))
    return S_indices, new_st
end

"""
    tied_sample(model::ProteinMPNN, ps, st, input::ProteinMPNNInput; 
                tied_positions::Union{Nothing, Vector{Vector{Int}}}=nothing,
                temperature=0.1, decoding_order=nothing, rng=Random.default_rng(),
                omit_AA_mask=nothing, bias_by_res=nothing, chain_mask=nothing)

Perform autoregressive sampling with tied positions to enforce identical generated sequences
across symmetric chains (homooligomer design). Logits from tied positions are pooled and averaged 
prior to generating a single synchronous selection.
"""
function tied_sample(model::ProteinMPNN, ps, st, input::ProteinMPNNInput; 
                     tied_positions::Union{Nothing, Vector{Vector{Int}}}=nothing,
           temperature=0.1, decoding_order=nothing, rng=Random.default_rng(),
                     omit_AA_mask=nothing, bias_by_res=nothing, chain_mask=nothing, gumbel_epsilon=1f-10)
    
    # 1. Feature Extraction & Encoding (Constant across sampling steps)
    atoms = backbone_atoms_with_cb(input.X)
    E_idx = get_knn_indices(atoms.CA, input.mask, model.k_neighbors)
    rbf_full = coordinate_rbf_features(atoms, E_idx; D_count=16)
    
    K, N, B = size(E_idx)
    pos_onehot = get_positional_features(input.residue_idx, input.chain_idx, E_idx)
    
    h_E0, st_edge = model.edge_projection((; pos=pos_onehot, rbf=rbf_full), ps.edge_projection, st.edge_projection)
    
    mask_attend = mask_attend_from_mask(input.mask, E_idx)
    C_node = size(ps.W_s.weight, 1)
    h_V0 = zeros(eltype(h_E0), C_node, N, B)
    
    (h_V_enc, h_E_enc, _, _, _), st_enc = model.encoder(
        (; node=h_V0, edge=h_E0, neighbor_idxs=E_idx, node_mask=input.mask, attn_mask=mask_attend),
        ps.encoder, st.encoder
    )
    
    # 2. Noise & Decoding Order setup
    if st.epsilon === nothing || size(st.epsilon) != (21, N, B)
        T = eltype(h_E0)
        U = rand(rng, T, 21, N, B)
        eps = -log.(-log.(U .+ T(gumbel_epsilon)) .+ T(gumbel_epsilon))
        st = merge(st, (epsilon = eps,))
    end
    
    if decoding_order === nothing
        decoding_order = stack([Random.shuffle(rng, 1:N) for _ in 1:B], dims=2) # (N, B)
    end
    
    S_indices = zeros(Int, N, B)
    h_S = zeros(eltype(h_V_enc), C_node, N, B)
    decoded_mask = falses(N, B)
    
    # 3. Group decoding order according to tied positions
    active_tied_positions = tied_positions === nothing ? Vector{Int}[] : tied_positions
    
    driver_order = decoding_order[:, 1] # Using first batch order as layout driver
    final_groups = Vector{Int}[]
    all_seen = Set{Int}()
    
    for pos in driver_order
        if pos in all_seen
            continue
        end
        # Check if position belongs to a user-specified tied group
        group_found = false
        for tied_grp in active_tied_positions
            if pos in tied_grp
                push!(final_groups, tied_grp)
                for p in tied_grp
                    push!(all_seen, p)
                end
                group_found = true
                break
            end
        end
        if !group_found
            # Untied positions become a singleton group
            push!(final_groups, [pos])
            push!(all_seen, pos)
        end
    end
    
    st_s = st.W_s
    st_dec = st.decoder
    st_out = st.W_out
    
    h_V = h_V_enc
    h_E = h_E_enc
    
    # 4. Autoregressive loop over groups instead of individual nodes
    for group in final_groups
        T = eltype(h_V_enc)
        pooled_logits = zeros(T, 21, B)
        
        # Step 4A: Run decoder and accumulate logits for all positions in group
        for pos in group
            # Create constant position vector across batch: (B,)
            t_pos = fill(pos, B)
            
            # Compute mask_bw based on current cumulative decoded_mask
            mask_bw = gather_neighbors(reshape(decoded_mask, 1, N, B), E_idx)
            mask_bw = dropdims(mask_bw, dims=1) .& mask_attend
            
            # Single step forward — pass h_V_enc for encoder V mixing
            (h_V, _, _, _, _, _, _), st_dec = decode_step(model.decoder,
                (; node=h_V, edge=h_E, seq=h_S, neighbor_idxs=E_idx, node_mask=input.mask, causal_mask=mask_bw, enc_node=h_V_enc),
                ps.decoder, st_dec, t_pos
            )
            
            # Get step logits — only for the selected position
            C_node = size(h_V, 1)
            h_V_pos = Array{eltype(h_V)}(undef, C_node, 1, B)
            @inbounds for b in 1:B
                for c in 1:C_node
                    h_V_pos[c, 1, b] = h_V[c, pos, b]
                end
            end
            step_out_logits, st_out = model.W_out(h_V_pos, ps.W_out, st_out)
            
            for b in 1:B
                l_node = step_out_logits[:, 1, b]
                if bias_by_res !== nothing
                    l_node = l_node .+ bias_by_res[:, pos, b]
                end
                if omit_AA_mask !== nothing
                    mask_view = @view omit_AA_mask[:, pos, b]
                    @. l_node = ifelse(mask_view, l_node - T(1e8), l_node)
                end
                pooled_logits[:, b] .+= l_node ./ length(group)
            end
        end
        
        # Step 4B: Sample single shared AA from pooled logits
        driver_pos = group[1]
        for b in 1:B
            # Use Gumbel-Max combined with the drivers noise
            group_l = (pooled_logits[:, b] .+ st.epsilon[:, driver_pos, b]) ./ temperature
            aa_idx = argmax(group_l)
            
            # Wildtype preservation check
            if chain_mask !== nothing && input.sequence !== nothing
                if !chain_mask[driver_pos, b]
                    aa_idx = input.sequence[driver_pos, b]
                end
            end
            
            # Step 4C: Synchronously scatter selected AA back to all members of the group
            for pos in group
                S_indices[pos, b] = aa_idx
                decoded_mask[pos, b] = true
                
                # Synchronize embeddings
                h_s_val = ps.W_s.weight[:, aa_idx]
                h_S[:, pos, b] .= h_s_val
            end
        end
    end
    
    new_st = merge(st, (edge_projection=st_edge, encoder=st_enc, W_s=st_s, decoder=st_dec, W_out=st_out))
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
    unconditional_probs(model::ProteinMPNN, ps, st, input::ProteinMPNNInput)

Compute unconditional log-probabilities P(s_i | Backbone) by setting sequence embeddings to zero
and evaluating via a single forward pass.
"""
function unconditional_probs(model::ProteinMPNN, ps, st, input::ProteinMPNNInput)
    # 1. Extract & encode backbone
    atoms = backbone_atoms_with_cb(input.X)
    E_idx = get_knn_indices(atoms.CA, input.mask, model.k_neighbors)
    rbf_full = coordinate_rbf_features(atoms, E_idx; D_count=16)
    
    K, N, B = size(E_idx)
    pos_onehot = get_positional_features(input.residue_idx, input.chain_idx, E_idx)
    
    h_E0, st_edge = model.edge_projection((; pos=pos_onehot, rbf=rbf_full), ps.edge_projection, st.edge_projection)
    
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
    
    new_st = merge(st, (edge_projection=st_edge, encoder=st_enc, decoder=st_dec, W_out=st_out))
    return logits, new_st
end

"""
    conditional_probs(model::ProteinMPNN, ps, st, input::ProteinMPNNInput; decoding_order=nothing)

Compute conditional log-probabilities P(s_i | s_{<i}, Backbone) based on a given decoding order.
Runs via a single parallelized forward pass using causal masking.
"""
function conditional_probs(model::ProteinMPNN, ps, st, input::ProteinMPNNInput; decoding_order=nothing)
    input.sequence === nothing && throw(ArgumentError("input.sequence must be provided for conditional probs"))
    
    # 1. Extract & encode backbone
    atoms = backbone_atoms_with_cb(input.X)
    E_idx = get_knn_indices(atoms.CA, input.mask, model.k_neighbors)
    rbf_full = coordinate_rbf_features(atoms, E_idx; D_count=16)
    
    K, N, B = size(E_idx)
    pos_onehot = get_positional_features(input.residue_idx, input.chain_idx, E_idx)
    
    h_E0, st_edge = model.edge_projection((; pos=pos_onehot, rbf=rbf_full), ps.edge_projection, st.edge_projection)
    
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
    
    new_st = merge(st, (edge_projection=st_edge, encoder=st_enc, W_s=st_s, decoder=st_dec, W_out=st_out))
    return logits, new_st
end

