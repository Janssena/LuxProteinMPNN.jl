"""
    score(model::ProteinMPNN, ps, st, input::ProteinMPNNInput)

Calculate the log-likelihood (scoring) of a given sequence for a fixed backbone.
Returns the logits and the cross-entropy loss.
"""
function score(model::ProteinMPNN, ps, st, input::ProteinMPNNInput)
    # Check if S is provided
    input.S === nothing && throw(ArgumentError("input.S must be provided for scoring"))
    
    # Run forward pass (model forward already implements scoring logic when S is present)
    logits, st_new = model(input, ps, st)
    
    return logits, st_new
end

"""
    sample(model::ProteinMPNN, ps, st, input::ProteinMPNNInput; 
           temperature=0.1f0, decoding_order=nothing, rng=Random.default_rng(),
           omit_AA_mask=nothing, bias_by_res=nothing, chain_mask=nothing)

Perform autoregressive sampling to generate a new sequence for a given backbone.
Supports optional constraints: omit_AA_mask (21, N, B), bias_by_res (21, N, B), and chain_mask (N, B).
"""
function sample(model::ProteinMPNN, ps, st, input::ProteinMPNNInput; 
                temperature=0.1f0, decoding_order=nothing, rng=Random.default_rng(),
                omit_AA_mask=nothing, bias_by_res=nothing, chain_mask=nothing)
    
    # 1. Feature Extraction & Encoding (Constant across sampling steps)
    atoms = backbone_atoms_with_cb(input.X)
    E_idx = get_knn_indices(atoms.CA, input.mask, model.k_neighbors)
    rbf_full = coordinate_rbf_features(atoms, E_idx; D_count=16)
    
    K, N, B = size(E_idx)
    pos_onehot = get_positional_features(input.residue_idx, input.chain_idx, E_idx)
    
    h_E0, st_edge = model.edge_projection((pos_onehot, rbf_full), ps.edge_projection, st.edge_projection)
    
    mask_attend = mask_attend_from_mask(input.mask, E_idx)
    C_node = size(ps.W_s.weight, 1)
    h_V0 = zeros(eltype(h_E0), C_node, N, B)
    
    (h_V_enc, h_E_enc, _, _, _), st_enc = model.encoder((h_V0, h_E0, E_idx, input.mask, mask_attend), ps.encoder, st.encoder)
    
    # 2. Noise (epsilon)
    if st.epsilon === nothing || size(st.epsilon) != (21, N, B)
        # Gumbel noise: -log(-log(U))
        U = rand(rng, Float32, 21, N, B)
        eps = -log.(-log.(U .+ 1e-10) .+ 1e-10)
        st = merge(st, (epsilon = eps,))
    end
    
    # 3. Autoregressive Decoding
    if decoding_order === nothing
        decoding_order = stack([shuffle(rng, 1:N) for _ in 1:B], dims=2) # (N, B)
    end
    
    S_indices = zeros(Int, N, B)
    h_S = zeros(eltype(h_V_enc), C_node, N, B)
    decoded_mask = zeros(Float32, N, B)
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
        # mask_bw[k, n, b] = 1 if neighbor E_idx[k, n, b] is already decoded
        mask_bw = gather_neighbors(reshape(decoded_mask, 1, N, B), E_idx)
        mask_bw = dropdims(mask_bw, dims=1) .* mask_attend
        
        # Decoder pass (Optimized O(N) step)
        (h_V, _, _, _, _, _), st_dec = decode_step(model.decoder, (h_V, h_E, h_S, E_idx, input.mask, mask_bw), ps.decoder, st_dec, t_pos)
        
        # Get logits for the current step: (21, N, B)
        logits, st_out = model.W_out(h_V, ps.W_out, st_out)
        
        for b in 1:B
            pos = t_pos[b]
            
            # Extract base logits
            step_logits = logits[:, pos, b]
            
            # 1. Apply bias_by_res logit modifiers if provided
            if bias_by_res !== nothing
                step_logits = step_logits .+ bias_by_res[:, pos, b]
            end
            
            # 2. Apply omit_AA_mask by subtracting large constant for blacklisted AAs
            if omit_AA_mask !== nothing
                step_logits = step_logits .- (omit_AA_mask[:, pos, b] .* 1.0f8)
            end
            
            # Logits + Gumbel noise: (21,)
            l = (step_logits .+ st.epsilon[:, pos, b]) ./ temperature
            
            # Argmax for sampling selection
            aa_idx = argmax(l)
            
            # 3. Wildtype preservation overrides
            if chain_mask !== nothing && input.S !== nothing
                is_designable = chain_mask[pos, b]
                if is_designable < 0.5f0 # Locks to WT when mask is 0
                    aa_idx = input.S[pos, b]
                end
            end
            
            S_indices[pos, b] = aa_idx
            
            # Update decoded_mask
            decoded_mask[pos, b] = 1.0f0
            
            # Update h_S using direct weight lookup (bypass OneHotArray)
            # ps.W_s.weight is (node_dims, 21)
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
                temperature=0.1f0, decoding_order=nothing, rng=Random.default_rng(),
                omit_AA_mask=nothing, bias_by_res=nothing, chain_mask=nothing)

Perform autoregressive sampling with tied positions to enforce identical generated sequences
across symmetric chains (homooligomer design). Logits from tied positions are pooled and averaged 
prior to generating a single synchronous selection.
"""
function tied_sample(model::ProteinMPNN, ps, st, input::ProteinMPNNInput; 
                     tied_positions::Union{Nothing, Vector{Vector{Int}}}=nothing,
                     temperature=0.1f0, decoding_order=nothing, rng=Random.default_rng(),
                     omit_AA_mask=nothing, bias_by_res=nothing, chain_mask=nothing)
    
    # 1. Feature Extraction & Encoding (Constant across sampling steps)
    atoms = backbone_atoms_with_cb(input.X)
    E_idx = get_knn_indices(atoms.CA, input.mask, model.k_neighbors)
    rbf_full = coordinate_rbf_features(atoms, E_idx; D_count=16)
    
    K, N, B = size(E_idx)
    pos_onehot = get_positional_features(input.residue_idx, input.chain_idx, E_idx)
    
    h_E0, st_edge = model.edge_projection((pos_onehot, rbf_full), ps.edge_projection, st.edge_projection)
    
    mask_attend = mask_attend_from_mask(input.mask, E_idx)
    C_node = size(ps.W_s.weight, 1)
    h_V0 = zeros(eltype(h_E0), C_node, N, B)
    
    (h_V_enc, h_E_enc, _, _, _), st_enc = model.encoder((h_V0, h_E0, E_idx, input.mask, mask_attend), ps.encoder, st.encoder)
    
    # 2. Noise & Decoding Order setup
    if st.epsilon === nothing || size(st.epsilon) != (21, N, B)
        U = rand(rng, Float32, 21, N, B)
        eps = -log.(-log.(U .+ 1e-10) .+ 1e-10)
        st = merge(st, (epsilon = eps,))
    end
    
    if decoding_order === nothing
        decoding_order = stack([shuffle(rng, 1:N) for _ in 1:B], dims=2) # (N, B)
    end
    
    S_indices = zeros(Int, N, B)
    h_S = zeros(eltype(h_V_enc), C_node, N, B)
    decoded_mask = zeros(Float32, N, B)
    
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
        pooled_logits = zeros(Float32, 21, B)
        
        # Step 4A: Run decoder and accumulate logits for all positions in group
        for pos in group
            # Create constant position vector across batch: (B,)
            t_pos = fill(pos, B)
            
            # Compute mask_bw based on current cumulative decoded_mask
            mask_bw = gather_neighbors(reshape(decoded_mask, 1, N, B), E_idx)
            mask_bw = dropdims(mask_bw, dims=1) .* mask_attend
            
            # Single step forward
            (h_V, _, _, _, _, _), st_dec = decode_step(model.decoder, (h_V, h_E, h_S, E_idx, input.mask, mask_bw), ps.decoder, st_dec, t_pos)
            
            # Get step logits (21, N, B)
            step_out_logits, st_out = model.W_out(h_V, ps.W_out, st_out)
            
            # Apply biases/omissions and pool
            for b in 1:B
                l_node = step_out_logits[:, pos, b]
                if bias_by_res !== nothing
                    l_node = l_node .+ bias_by_res[:, pos, b]
                end
                if omit_AA_mask !== nothing
                    l_node = l_node .- (omit_AA_mask[:, pos, b] .* 1.0f8)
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
            if chain_mask !== nothing && input.S !== nothing
                if chain_mask[driver_pos, b] < 0.5f0
                    aa_idx = input.S[driver_pos, b]
                end
            end
            
            # Step 4C: Synchronously scatter selected AA back to all members of the group
            for pos in group
                S_indices[pos, b] = aa_idx
                decoded_mask[pos, b] = 1.0f0
                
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
function Random.rand(rng::AbstractRNG, c::Categorical)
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
    
    h_E0, st_edge = model.edge_projection((pos_onehot, rbf_full), ps.edge_projection, st.edge_projection)
    
    mask_attend = mask_attend_from_mask(input.mask, E_idx)
    C_node = size(ps.W_s.weight, 1)
    h_V0 = zeros(eltype(h_E0), C_node, N, B)
    
    (h_V_enc, h_E_enc, _, _, _), st_enc = model.encoder((h_V0, h_E0, E_idx, input.mask, mask_attend), ps.encoder, st.encoder)
    
    # 2. Unconditional Sequence & Causal Mask (all zeros)
    h_S = zeros(eltype(h_V_enc), C_node, N, B)
    mask_bw = zeros(eltype(h_V_enc), K, N, B) # Nothing is decoded yet
    
    # 3. Single parallel forward pass through decoder
    (h_V_dec, _, _, _, _, _), st_dec = model.decoder((h_V_enc, h_E_enc, h_S, E_idx, input.mask, mask_bw), ps.decoder, st.decoder)
    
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
    input.S === nothing && throw(ArgumentError("input.S must be provided for conditional probs"))
    
    # 1. Extract & encode backbone
    atoms = backbone_atoms_with_cb(input.X)
    E_idx = get_knn_indices(atoms.CA, input.mask, model.k_neighbors)
    rbf_full = coordinate_rbf_features(atoms, E_idx; D_count=16)
    
    K, N, B = size(E_idx)
    pos_onehot = get_positional_features(input.residue_idx, input.chain_idx, E_idx)
    
    h_E0, st_edge = model.edge_projection((pos_onehot, rbf_full), ps.edge_projection, st.edge_projection)
    
    mask_attend = mask_attend_from_mask(input.mask, E_idx)
    C_node = size(ps.W_s.weight, 1)
    h_V0 = zeros(eltype(h_E0), C_node, N, B)
    
    (h_V_enc, h_E_enc, _, _, _), st_enc = model.encoder((h_V0, h_E0, E_idx, input.mask, mask_attend), ps.encoder, st.encoder)
    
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
    mask_bw = (time_neighbors .< reshape(decoding_time, 1, N, B)) .* mask_attend
    
    # 4. Sequence Embeddings
    S_onehot = one_hot_aa(input.S, 21)
    h_S, st_s = model.W_s(S_onehot, ps.W_s, st.W_s)
    
    # 5. Parallel forward decoder pass
    (h_V_dec, _, _, _, _, _), st_dec = model.decoder((h_V_enc, h_E_enc, h_S, E_idx, input.mask, mask_bw), ps.decoder, st.decoder)
    
    # 6. Compute logits
    logits, st_out = model.W_out(h_V_dec, ps.W_out, st.W_out)
    
    new_st = merge(st, (edge_projection=st_edge, encoder=st_enc, W_s=st_s, decoder=st_dec, W_out=st_out))
    return logits, new_st
end

