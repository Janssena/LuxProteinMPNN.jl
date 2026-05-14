module Inference

using Lux
using Random
using OneHotArrays
using Reactant
using ..NNOps
using ..Features
using ..Alphabet
using ..ProteinMPNNModel
using ..Decoder

export score, sample, reactant_sample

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
           temperature=0.1f0, decoding_order=nothing, rng=Random.default_rng())

Perform autoregressive sampling to generate a new sequence for a given backbone.
"""
function sample(model::ProteinMPNN, ps, st, input::ProteinMPNNInput; 
                temperature=0.1f0, decoding_order=nothing, rng=Random.default_rng())
    
    # 1. Feature Extraction & Encoding (Constant across sampling steps)
    atoms = Features.backbone_atoms_with_cb(input.X)
    E_idx = NNOps.get_knn_indices(atoms.CA, input.mask, model.k_neighbors)
    rbf_full = Features.coordinate_rbf_features(atoms, E_idx; D_count=16)
    
    K, N, B = size(E_idx)
    pos_onehot = ProteinMPNNModel.get_positional_features(input.residue_idx, input.chain_idx, E_idx)
    
    h_E0, st_edge = model.edge_projection((pos_onehot, rbf_full), ps.edge_projection, st.edge_projection)
    
    mask_attend = Features.mask_attend_from_mask(input.mask, E_idx)
    C_node = size(ps.W_s.weight, 1)
    h_V0 = zeros(eltype(h_E0), C_node, N, B)
    
    (h_V_enc, h_E_enc, _, _, _), st_enc = model.encoder((h_V0, h_E0, E_idx, input.mask, mask_attend), ps.encoder, st.encoder)
    
    # 2. Noise (epsilon) - Should be handled outside for Reactant
    if st.epsilon === nothing || size(st.epsilon) != (21, N, B)
        # This part will fail in Reactant if epsilon is not provided
        if input.X isa Reactant.TracedRArray
             throw(ArgumentError("st.epsilon must be provided when using Reactant"))
        end
        # Gumbel noise: -log(-log(U))
        U = rand(rng, Float32, 21, N, B)
        eps = -log.(-log.(U .+ 1e-10) .+ 1e-10)
        st = merge(st, (epsilon = eps,))
    end
    
    # 3. Autoregressive Decoding - Should be handled outside for Reactant
    if decoding_order === nothing
        if input.X isa Reactant.TracedRArray
             throw(ArgumentError("decoding_order must be provided when using Reactant"))
        end
        decoding_order = stack([shuffle(rng, 1:N) for _ in 1:B], dims=2) # (N, B)
    end
    
    if input.X isa Reactant.TracedRArray
        S_indices = Reactant.zeros(Int, N, B)
        h_S = Reactant.zeros(eltype(h_V_enc), C_node, N, B)
        decoded_mask = Reactant.zeros(Float32, N, B)
    else
        S_indices = zeros(Int, N, B)
        h_S = zeros(eltype(h_V_enc), C_node, N, B)
        decoded_mask = zeros(Float32, N, B)
    end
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
        mask_bw = NNOps.gather_neighbors(reshape(decoded_mask, 1, N, B), E_idx)
        mask_bw = dropdims(mask_bw, dims=1) .* mask_attend
        
        # Decoder pass (Optimized O(N) step)
        (h_V, _, _, _, _, _), st_dec = Decoder.decode_step(model.decoder, (h_V, h_E, h_S, E_idx, input.mask, mask_bw), ps.decoder, st_dec, t_pos)
        
        # Get logits for the current step: (21, N, B)
        logits, st_out = model.W_out(h_V, ps.W_out, st_out)
        
        # 1. Gumbel-max sampling for the current positions across all batches
        # logits: (21, N, B), epsilon: (21, N, B)
        # We need to extract the values at t_pos for each batch
        
        # Vectorized gather of logits and epsilon for t_pos
        # This is equivalent to: [logits[:, t_pos[b], b] for b in 1:B]
        # In Lux/Reactant we can use a more direct gather if we want, but 
        # let's try a batch-aware indexing first.
        
        # Extract logits and noise for current step (21, B)
        # We use a trick: linear indexing or broadcasted gather
        # For simplicity in tracing, we can use a small loop if B is small, 
        # but let's try to be as vectorized as possible.
        
        # We'll use a slightly different approach for Reactant-friendly gather
        # t_pos is (B,)
        
        # Logits at current positions: (21, B)
        # We can't do logits[:, t_pos, 1:B] easily if t_pos varies per batch
        # So we use a loop over batches but keep the logic inside simple
        
        for b in 1:B
            pos = t_pos[b]
            # Logits + Gumbel noise: (21,)
            l = (logits[:, pos, b] .+ st.epsilon[:, pos, b]) ./ temperature
            
            # Argmax for sampling
            aa_idx = argmax(l)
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

# Reactant-optimized sampling
function reactant_sample(model::ProteinMPNN, ps, st, input::ProteinMPNNInput; 
                         temperature=0.1f0, decoding_order=nothing)
    # We use a wrapper to handle the compilation
    # Reactant requires tracing through the parameters
    # Note: rng is usually not handled well by tracers, 
    # but for inference we often want deterministic or state-managed noise.
    
    # Pre-compile the kernel if needed
    # Pre-generate epsilon and decoding_order
    atoms = Features.backbone_atoms_with_cb(input.X)
    _, N, B = size(input.X)
    if st.epsilon === nothing || size(st.epsilon) != (21, N, B)
        U = rand(Float32, 21, N, B)
        eps = -log.(-log.(U .+ 1e-10) .+ 1e-10)
        st = merge(st, (epsilon = eps,))
    end
    if decoding_order === nothing
        decoding_order = stack([shuffle(1:N) for _ in 1:B], dims=2)
    end

    # Wrap sample to handle keyword arguments as positional
    _sample_wrapper(_m, _p, _s, _i) = sample(_m, _p, _s, _i; temperature=temperature, decoding_order=decoding_order)
    
    println("Compiling Reactant kernel (this may take a minute)...")
    compiled_sample = Reactant.compile(_sample_wrapper, (model, ps, st, input))
    
    return compiled_sample(model, ps, st, input)
end

end # module
