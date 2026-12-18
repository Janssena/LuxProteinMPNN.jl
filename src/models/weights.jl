# Name of the lazy Julia Artifact (see Artifacts.toml) bundling every checkpoint.
# The bundle is only downloaded the first time `artifact"proteinmpnn_weights"` is
# accessed, then cached in the Julia depot. No Python / HuggingFace at runtime.
const WEIGHTS_ARTIFACT = "proteinmpnn_weights"

# Symbolic weight registry -> path of the checkpoint *inside* the artifact bundle.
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
    # NOTE: upstream ships CA weights only up to v_48_020 (no v_48_030).
    :ca_48_002 => "ca_model_weights/v_48_002.safetensors",
    :ca_48_010 => "ca_model_weights/v_48_010.safetensors",
    :ca_48_020 => "ca_model_weights/v_48_020.safetensors",
)

"""
    download_checkpoint(preset::Symbol)

Resolve the local filesystem path to a pre-trained checkpoint's `.safetensors`.

The weights are shipped as a single lazy Julia Artifact. The first call downloads and
caches the bundle in the Julia depot (subsequent calls are offline); the returned path
points at the requested checkpoint inside that cached bundle.
"""
function download_checkpoint(preset::Symbol)
    haskey(CHECKPOINT_REGISTRY, preset) || throw(ArgumentError("Unknown preset: $preset. Choose from $(keys(CHECKPOINT_REGISTRY))"))

    # `@artifact_str` triggers the lazy download on first access (needs LazyArtifacts loaded).
    bundle_dir = @artifact_str(WEIGHTS_ARTIFACT)
    local_path = joinpath(bundle_dir, CHECKPOINT_REGISTRY[preset])

    isfile(local_path) || throw(ErrorException("Checkpoint file not found in artifact bundle: $local_path"))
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

# Architecture spec fully determined by a checkpoint preset. The official ProteinMPNN
# releases all share hidden size 128 and 3+3 layers; the preset name encodes the model
# family and the neighbour count (`v_<k>_<noise>`, e.g. vanilla_48_020 -> k=48).
struct PresetConfig
    ca_only::Bool
    node_dims::Int
    edge_dims::Int
    num_encoder_layers::Int
    num_decoder_layers::Int
    k_neighbors::Int
end

"""
    preset_config(preset::Symbol) -> PresetConfig

Resolve the model architecture implied by a checkpoint `preset`. The architecture is a
property of the weights, not a user choice, so it is derived here rather than accepted as
keyword arguments.
"""
function preset_config(preset::Symbol)
    haskey(CHECKPOINT_REGISTRY, preset) || throw(ArgumentError("Unknown preset: $preset. Available: $(sort(collect(keys(CHECKPOINT_REGISTRY))))"))

    parts = split(string(preset), "_")   # e.g. ["vanilla", "48", "020"]
    family = parts[1]
    k_neighbors = length(parts) >= 2 ? parse(Int, parts[2]) : 48

    return PresetConfig(
        family == "ca",   # ca_only flag
        128, 128,         # node_dims, edge_dims (fixed across official releases)
        3, 3,             # encoder / decoder layers
        k_neighbors,
    )
end

"""
    ProteinMPNN(preset::Symbol; rng=Random.default_rng(), gelu=Lux.gelu)

The `preset` selects the model dimensions and weights (see [`preset_config`](@ref)).
Lazily fetches the pre-trained weights, initializes state, and returns `(model, ps, st)`
ready for inference.

The hidden layers use Lux's tanh approximation by default. To use the error-function
GELU, load `NNlib` and `SpecialFunctions` and pass `gelu=NNlib.gelu_erf`. The same
keyword is available on `ProteinMPNN(node_dims, edge_dims; ...)`.
"""
function ProteinMPNN(preset::Symbol; rng=Random.default_rng(), gelu=Lux.gelu)
    cfg = preset_config(preset)

    # 1. Instantiate the architecture implied by the preset. CA-only checkpoints use a distinct
    #    Cα-only feature pipeline (9 Cα-pair RBFs + coarse orientation → 167-dim edge input).
    model = ProteinMPNN(cfg.node_dims, cfg.edge_dims;
                        num_encoder_layers=cfg.num_encoder_layers,
                        num_decoder_layers=cfg.num_decoder_layers,
                        k_neighbors=cfg.k_neighbors,
                        ca_only=cfg.ca_only, gelu)

    # 2. Dry-run setup to construct shape containers.
    ps, st = Lux.setup(rng, model)

    # 3. Lazily resolve path and map parameters.
    path = download_checkpoint(preset)
    ps_weighted = load_pretrained_weights(model, ps, path)

    return model, ps_weighted, st
end

