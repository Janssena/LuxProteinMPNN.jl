# Function to sync Lux parameters to ProteinMPNN reference structs
function sync_params!(ref_obj, lux_ps)
    # This will be specialized for different structs
end

# Specialized sync for PositionWiseFFParams
function sync_ff!(ref_ff, lux_ps)
    ref_ff.W_in_w .= lux_ps.layer_1.weight'
    ref_ff.W_in_b .= lux_ps.layer_1.bias
    ref_ff.W_out_w .= lux_ps.layer_2.weight'
    ref_ff.W_out_b .= lux_ps.layer_2.bias
end

# Specialized sync for EncLayerParams
function sync_enc!(ref_enc, lux_ps)
    ref_enc.W1_w .= lux_ps.message_mlp.layer_1.weight'
    ref_enc.W1_b .= lux_ps.message_mlp.layer_1.bias
    ref_enc.W2_w .= lux_ps.message_mlp.layer_2.weight'
    ref_enc.W2_b .= lux_ps.message_mlp.layer_2.bias
    ref_enc.W3_w .= lux_ps.message_mlp.layer_3.weight'
    ref_enc.W3_b .= lux_ps.message_mlp.layer_3.bias
    
    ref_enc.W11_w .= lux_ps.edge_mlp.layer_1.weight'
    ref_enc.W11_b .= lux_ps.edge_mlp.layer_1.bias
    ref_enc.W12_w .= lux_ps.edge_mlp.layer_2.weight'
    ref_enc.W12_b .= lux_ps.edge_mlp.layer_2.bias
    ref_enc.W13_w .= lux_ps.edge_mlp.layer_3.weight'
    ref_enc.W13_b .= lux_ps.edge_mlp.layer_3.bias
    
    ref_enc.norm1_scale .= vec(lux_ps.norm1.scale)
    ref_enc.norm1_offset .= vec(lux_ps.norm1.bias)
    ref_enc.norm2_scale .= vec(lux_ps.norm2.scale)
    ref_enc.norm2_offset .= vec(lux_ps.norm2.bias)
    ref_enc.norm3_scale .= vec(lux_ps.norm3.scale)
    ref_enc.norm3_offset .= vec(lux_ps.norm3.bias)
    
    sync_ff!(ref_enc.dense, lux_ps.ff_mlp)
end

# Specialized sync for DecLayerParams
function sync_dec!(ref_dec, lux_ps)
    ref_dec.W1_w .= lux_ps.message_mlp.layer_1.weight'
    ref_dec.W1_b .= lux_ps.message_mlp.layer_1.bias
    ref_dec.W2_w .= lux_ps.message_mlp.layer_2.weight'
    ref_dec.W2_b .= lux_ps.message_mlp.layer_2.bias
    ref_dec.W3_w .= lux_ps.message_mlp.layer_3.weight'
    ref_dec.W3_b .= lux_ps.message_mlp.layer_3.bias
    
    ref_dec.norm1_scale .= vec(lux_ps.norm1.scale)
    ref_dec.norm1_offset .= vec(lux_ps.norm1.bias)
    ref_dec.norm2_scale .= vec(lux_ps.norm2.scale)
    ref_dec.norm2_offset .= vec(lux_ps.norm2.bias)
    
    sync_ff!(ref_dec.dense, lux_ps.ff_mlp)
end

# Specialized sync for EdgeProjectionParams
function sync_edge_proj!(ref_ep, lux_ps)
    ref_ep.positional_w .= lux_ps.pos_proj.weight'
    ref_ep.positional_b .= lux_ps.pos_proj.bias
    ref_ep.edge_w .= lux_ps.edge_proj.weight'
    ref_ep.norm_scale .= vec(lux_ps.norm.scale)
    ref_ep.norm_offset .= vec(lux_ps.norm.bias)
end

function sync_model!(ref_params, lux_ps)
    sync_edge_proj!(ref_params.edge_projection, lux_ps.edge_projection)
    
    ref_params.W_e_w .= lux_ps.W_e.weight'
    ref_params.W_e_b .= lux_ps.W_e.bias
    
    # We need to be careful with names.
    # W_s in Lux is Dense, but in Ref it's just a weight matrix [21, D]
    ref_params.W_s .= lux_ps.W_s.weight'
    
    for i in 1:length(ref_params.enc_layers)
        sync_enc!(ref_params.enc_layers[i], lux_ps.encoder[Symbol("layer_$i")])
    end
    for i in 1:length(ref_params.dec_layers)
        sync_dec!(ref_params.dec_layers[i], lux_ps.decoder[Symbol("layer_$i")])
    end
    
    ref_params.W_out_w .= lux_ps.W_out.weight'
    ref_params.W_out_b .= lux_ps.W_out.bias
    
    return ref_params
end

# --- build a reference-Julia ProteinMPNNParams from Lux params (for benchmarks) ----------------
# Reference weights are stored transposed relative to Lux (Lux Dense weight is (out, in)).
_refw(w) = zeros(Float32, reverse(size(w))...)   # (out,in) Lux -> (in,out) ref
_refv(b) = zeros(Float32, length(b))

ref_ff_from_lux(p) = RefMPNN.PositionWiseFFParams(
    _refw(p.layer_1.weight), _refv(p.layer_1.bias),
    _refw(p.layer_2.weight), _refv(p.layer_2.bias))

ref_enc_from_lux(p) = RefMPNN.EncLayerParams(
    _refw(p.message_mlp.layer_1.weight), _refv(p.message_mlp.layer_1.bias),
    _refw(p.message_mlp.layer_2.weight), _refv(p.message_mlp.layer_2.bias),
    _refw(p.message_mlp.layer_3.weight), _refv(p.message_mlp.layer_3.bias),
    _refw(p.edge_mlp.layer_1.weight), _refv(p.edge_mlp.layer_1.bias),
    _refw(p.edge_mlp.layer_2.weight), _refv(p.edge_mlp.layer_2.bias),
    _refw(p.edge_mlp.layer_3.weight), _refv(p.edge_mlp.layer_3.bias),
    _refv(p.norm1.scale), _refv(p.norm1.bias),
    _refv(p.norm2.scale), _refv(p.norm2.bias),
    _refv(p.norm3.scale), _refv(p.norm3.bias),
    ref_ff_from_lux(p.ff_mlp))

ref_dec_from_lux(p) = RefMPNN.DecLayerParams(
    _refw(p.message_mlp.layer_1.weight), _refv(p.message_mlp.layer_1.bias),
    _refw(p.message_mlp.layer_2.weight), _refv(p.message_mlp.layer_2.bias),
    _refw(p.message_mlp.layer_3.weight), _refv(p.message_mlp.layer_3.bias),
    _refv(p.norm1.scale), _refv(p.norm1.bias),
    _refv(p.norm2.scale), _refv(p.norm2.bias),
    ref_ff_from_lux(p.ff_mlp))

ref_edge_proj_from_lux(p) = RefMPNN.EdgeProjectionParams(
    _refw(p.pos_proj.weight), _refv(p.pos_proj.bias),
    _refw(p.edge_proj.weight), _refv(p.norm.scale), _refv(p.norm.bias))

"""
    ref_params_from_lux(ps; K, num_layers=3) -> RefMPNN.ProteinMPNNParams

Build a reference-Julia `ProteinMPNNParams` shaped from Lux params `ps`, then copy the actual
values across via `sync_model!`. Lets the RefJulia encoder/decoder/score/sample run from the same
weights as the Lux model for like-for-like benchmarking.
"""
function ref_params_from_lux(ps; K, num_layers=3)
    refp = RefMPNN.ProteinMPNNParams(
        ref_edge_proj_from_lux(ps.edge_projection),
        _refw(ps.W_e.weight), _refv(ps.W_e.bias),
        _refw(ps.W_s.weight),
        [ref_enc_from_lux(ps.encoder[Symbol("layer_$i")]) for i in 1:num_layers],
        [ref_dec_from_lux(ps.decoder[Symbol("layer_$i")]) for i in 1:num_layers],
        _refw(ps.W_out.weight), _refv(ps.W_out.bias),
        Int(K))
    return sync_model!(refp, ps)
end

# Conversion helper for [C, N, B] to [L, C] for reference nodes
function lux_to_ref_nodes(h_V)
    # (C, N, B) -> (N, C) (assuming B=1 for single protein tests)
    return collect(h_V[:, :, 1]')
end

# Conversion helper for [C, K, N, B] to [L, K, C] for reference edges
function lux_to_ref_edges(h_E)
    # (C, K, N, B) -> (N, K, C)
    return permutedims(h_E[:, :, :, 1], (3, 2, 1))
end

function lux_to_ref_coords(X)
    # (3, 4, N, B) -> (N, 4, 3)
    return permutedims(X[:, :, :, 1], (3, 2, 1))
end

