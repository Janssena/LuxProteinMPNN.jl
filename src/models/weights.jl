const DEFAULT_HF_REPO_ID = "MurrellLab/ProteinMPNN.jl"
const DEFAULT_HF_REVISION = "main"

# Symbolic weight registry linking to HF Hub relative paths
const CHECKPOINT_REGISTRY = Dict{Symbol, String}(
    # Vanilla model weights
    :vanilla_48_002 => "vanilla_model_weights/v_48_002.safetensors",
    :vanilla_48_010 => "vanilla_model_weights/v_48_010.safetensors",
    :vanilla_48_020 => "vanilla_model_weights/v_48_020.safetensors",
    :vanilla_48_030 => "vanilla_model_weights/v_48_030.safetensors",
    
    # Soluble model weights
    :soluble_48_002 => "soluble_model_weights/v_48_002.safetensors",
    :soluble_48_010 => "soluble_model_weights/v_48_010.safetensors",
    :soluble_48_020 => "soluble_model_weights/v_48_020.safetensors",
    :soluble_48_030 => "soluble_model_weights/v_48_030.safetensors",
    
    # CA-only model weights
    :ca_48_002 => "ca_model_weights/v_48_002.safetensors",
    :ca_48_010 => "ca_model_weights/v_48_010.safetensors",
    :ca_48_020 => "ca_model_weights/v_48_020.safetensors",
    :ca_48_030 => "ca_model_weights/v_48_030.safetensors",
)

"""
    download_checkpoint(preset::Symbol; repo_id=DEFAULT_HF_REPO_ID, revision=DEFAULT_HF_REVISION)

Download the pre-trained checkpoint from HuggingFaceHub lazily, leveraging standard local caches.
Returns the fully qualified local filesystem path.
"""
function download_checkpoint(preset::Symbol; repo_id=DEFAULT_HF_REPO_ID, revision=DEFAULT_HF_REVISION)
    haskey(CHECKPOINT_REGISTRY, preset) || throw(ArgumentError("Unknown preset: $preset. Choose from $(keys(CHECKPOINT_REGISTRY))"))
    
    filename = CHECKPOINT_REGISTRY[preset]
    
    # Invoke the native Hugging Face caching downloader
    local_path = HuggingFaceApi.hf_hub_download(
        repo_id,
        filename;
        revision = revision,
        cache = true
    )
    return local_path
end

# Helper: Safely extract PyTorch linear parameters directly into Lux Dense properties
function _extract_dense(state_dict, prefix, expected_ps)
    w_key = "$(prefix).weight"
    b_key = "$(prefix).bias"
    
    haskey(state_dict, w_key) || throw(KeyError("Missing weight key: $w_key"))
    haskey(state_dict, b_key) || throw(KeyError("Missing bias key: $b_key"))
    
    w = Float32.(state_dict[w_key])
    b = Float32.(state_dict[b_key])
    
    # Assert dimension alignment to block silent broadcasting bugs
    if size(w) != size(expected_ps.weight)
        throw(DimensionMismatch("Dense weights at $prefix: expected $(size(expected_ps.weight)), got $(size(w))"))
    end
    if size(b) != size(expected_ps.bias)
        throw(DimensionMismatch("Dense bias at $prefix: expected $(size(expected_ps.bias)), got $(size(b))"))
    end
    
    return (weight = w, bias = b)
end

# Helper: Safely extract normalization scale/offset into 3D Lux LayerNorm properties
function _extract_norm(state_dict, prefix, expected_ps)
    w_key = "$(prefix).weight"
    b_key = "$(prefix).bias"
    
    haskey(state_dict, w_key) || throw(KeyError("Missing norm weight key: $w_key"))
    haskey(state_dict, b_key) || throw(KeyError("Missing norm bias key: $b_key"))
    
    # Dynamically reshape flat weights to match expected Lux structure (either 3D or 4D)
    target_shape = size(expected_ps.scale)
    w = reshape(Float32.(state_dict[w_key]), target_shape)
    b = reshape(Float32.(state_dict[b_key]), target_shape)
    
    if size(w) != size(expected_ps.scale)
        throw(DimensionMismatch("Norm scale at $prefix: expected $(size(expected_ps.scale)), got $(size(w))"))
    end
    if size(b) != size(expected_ps.bias)
        throw(DimensionMismatch("Norm bias at $prefix: expected $(size(expected_ps.bias)), got $(size(b))"))
    end
    
    return (scale = w, bias = b)
end

"""
    load_pretrained_weights(model::ProteinMPNN, ps, filepath::AbstractString)

Construct a parameter tree (`ps`) structure populated by official Float32 weights mapped directly 
from PyTorch SafeTensors into Lux conventions.
"""
function load_pretrained_weights(model::ProteinMPNN, ps, filepath::AbstractString)
    # Read safe tensors structure (zero-copy)
    state_dict = SafeTensors.load_safetensors(filepath)
    
    # 1. Edge Projection
    ep_ps = (
        pos_proj = _extract_dense(state_dict, "features.embeddings.linear", ps.edge_projection.pos_proj),
        edge_proj = (
            weight = Float32.(state_dict["features.edge_embedding.weight"]),
        ),
        norm = _extract_norm(state_dict, "features.norm_edges", ps.edge_projection.norm)
    )
    
    if size(ep_ps.edge_proj.weight) != size(ps.edge_projection.edge_proj.weight)
        throw(DimensionMismatch("Edge proj embedding: expected $(size(ps.edge_projection.edge_proj.weight)), got $(size(ep_ps.edge_proj.weight))"))
    end
    
    # 2. Core Layers
    W_e_ps = _extract_dense(state_dict, "W_e", ps.W_e)
    
    # PyTorch W_s Embedding is [21, dims] while Lux Dense expects [dims, 21] (transposed)
    W_s_weight = permutedims(Float32.(state_dict["W_s.weight"]), (2, 1))
    if size(W_s_weight) != size(ps.W_s.weight)
        throw(DimensionMismatch("W_s Embedding: expected $(size(ps.W_s.weight)), got $(size(W_s_weight))"))
    end
    W_s_ps = (
        weight = W_s_weight,
    )
    
    W_out_ps = _extract_dense(state_dict, "W_out", ps.W_out)
    
    # 3. Encoder Stack (3 layers)
    enc_layers_mapped = []
    for i in 0:2
        lux_key = Symbol("layer_$(i+1)")
        expected_layer = ps.encoder[lux_key]
        pfx = "encoder_layers.$i"
        
        lyr = (
            message_mlp = (
                layer_1 = _extract_dense(state_dict, "$(pfx).W1", expected_layer.message_mlp.layer_1),
                layer_2 = _extract_dense(state_dict, "$(pfx).W2", expected_layer.message_mlp.layer_2),
                layer_3 = _extract_dense(state_dict, "$(pfx).W3", expected_layer.message_mlp.layer_3)
            ),
            edge_mlp = (
                layer_1 = _extract_dense(state_dict, "$(pfx).W11", expected_layer.edge_mlp.layer_1),
                layer_2 = _extract_dense(state_dict, "$(pfx).W12", expected_layer.edge_mlp.layer_2),
                layer_3 = _extract_dense(state_dict, "$(pfx).W13", expected_layer.edge_mlp.layer_3)
            ),
            ff_mlp = (
                layer_1 = _extract_dense(state_dict, "$(pfx).dense.W_in", expected_layer.ff_mlp.layer_1),
                layer_2 = _extract_dense(state_dict, "$(pfx).dense.W_out", expected_layer.ff_mlp.layer_2)
            ),
            norm1 = _extract_norm(state_dict, "$(pfx).norm1", expected_layer.norm1),
            norm2 = _extract_norm(state_dict, "$(pfx).norm2", expected_layer.norm2),
            norm3 = _extract_norm(state_dict, "$(pfx).norm3", expected_layer.norm3)
        )
        push!(enc_layers_mapped, lyr)
    end
    encoder_ps = (
        layer_1 = enc_layers_mapped[1],
        layer_2 = enc_layers_mapped[2],
        layer_3 = enc_layers_mapped[3]
    )
    
    # 4. Decoder Stack (3 layers)
    dec_layers_mapped = []
    for i in 0:2
        lux_key = Symbol("layer_$(i+1)")
        expected_layer = ps.decoder[lux_key]
        pfx = "decoder_layers.$i"
        
        lyr = (
            message_mlp = (
                layer_1 = _extract_dense(state_dict, "$(pfx).W1", expected_layer.message_mlp.layer_1),
                layer_2 = _extract_dense(state_dict, "$(pfx).W2", expected_layer.message_mlp.layer_2),
                layer_3 = _extract_dense(state_dict, "$(pfx).W3", expected_layer.message_mlp.layer_3)
            ),
            ff_mlp = (
                layer_1 = _extract_dense(state_dict, "$(pfx).dense.W_in", expected_layer.ff_mlp.layer_1),
                layer_2 = _extract_dense(state_dict, "$(pfx).dense.W_out", expected_layer.ff_mlp.layer_2)
            ),
            norm1 = _extract_norm(state_dict, "$(pfx).norm1", expected_layer.norm1),
            norm2 = _extract_norm(state_dict, "$(pfx).norm2", expected_layer.norm2)
        )
        push!(dec_layers_mapped, lyr)
    end
    decoder_ps = (
        layer_1 = dec_layers_mapped[1],
        layer_2 = dec_layers_mapped[2],
        layer_3 = dec_layers_mapped[3]
    )
    
    return (
        W_s = W_s_ps,
        edge_projection = ep_ps,
        W_e = W_e_ps,
        encoder = encoder_ps,
        decoder = decoder_ps,
        W_out = W_out_ps
    )
end

"""
    ProteinMPNN(preset::Symbol; node_dims=128, edge_dims=128, rng=Random.default_rng())

High-level factory constructor. Lazily fetches canonical pre-trained weights for the given `preset`, 
initializes state, and returns a functional `(model, ps, st)` tuple ready for inference.
"""
function ProteinMPNN(preset::Symbol; node_dims=128, edge_dims=128, rng=Random.default_rng())
    haskey(CHECKPOINT_REGISTRY, preset) || throw(ArgumentError("Unknown preset: $preset. Available: $(keys(CHECKPOINT_REGISTRY))"))
    
    # Extract k_neighbors from preset string format, e.g. :vanilla_48_020 -> 48
    name_str = string(preset)
    m = match(r"_(\d+)_", name_str)
    k_neighbors = m !== nothing ? parse(Int, m.captures[1]) : 48
    
    # 1. Instantiate architecture
    model = ProteinMPNN(node_dims, edge_dims; k_neighbors=k_neighbors)
    
    # 2. Dry-run setup to construct shape containers
    ps, st = Lux.setup(rng, model)
    
    # 3. Lazily resolve path and map parameters
    path = download_checkpoint(preset)
    ps_weighted = load_pretrained_weights(model, ps, path)
    
    return model, ps_weighted, st
end

