# ==============================================================================
# Python/PyTorch helper functions for weight sync and array conversion.
# Shared between pyparity.jl and benchmark scripts.
# ==============================================================================

py_dtype(::Type{Float32}) = torch.float32
py_dtype(::Type{Int32}) = torch.int32
py_dtype(::Type{Int64}) = torch.int64
py_dtype(::Type{Bool}) = torch.bool

function to_py(x::AbstractArray{T}; device="cpu") where T
    return torch.from_numpy(collect(x)).to(py_dtype(T)).to(device).contiguous()
end

function copy_jl_ps_to_py!(py::PyObject, jl::AbstractArray{T}) where T
    @assert py"type"(py) == torch.nn.Parameter "Passed PyObject is not a torch.nn.Parameter"
    @assert py.shape == size(jl) "Shape mismatch: Py $(py.shape) vs Jl $(size(jl))"
    py.data = to_py(jl)
    return nothing
end

function sync_dense!(py::PyObject, jl::NamedTuple)
    copy_jl_ps_to_py!(py.weight, jl.weight)
    if :bias ∈ keys(jl) && py"hasattr"(py, "bias") && !isnothing(py.bias)
        copy_jl_ps_to_py!(py.bias, jl.bias)
    end
end

function sync_layernorm!(py::PyObject, jl::NamedTuple)
    copy_jl_ps_to_py!(py.weight, vec(jl.scale))
    copy_jl_ps_to_py!(py.bias, vec(jl.bias))
end

function sync_enc_layer!(py::PyObject, jl::NamedTuple)
    sync_dense!(py.W1, jl.message_mlp.layer_1)
    sync_dense!(py.W2, jl.message_mlp.layer_2)
    sync_dense!(py.W3, jl.message_mlp.layer_3)
    sync_dense!(py.W11, jl.edge_mlp.layer_1)
    sync_dense!(py.W12, jl.edge_mlp.layer_2)
    sync_dense!(py.W13, jl.edge_mlp.layer_3)
    sync_layernorm!(py.norm1, jl.norm1)
    sync_layernorm!(py.norm2, jl.norm2)
    sync_layernorm!(py.norm3, jl.norm3)
    sync_dense!(py.dense.W_in, jl.ff_mlp.layer_1)
    sync_dense!(py.dense.W_out, jl.ff_mlp.layer_2)
end

function sync_dec_layer!(py::PyObject, jl::NamedTuple)
    sync_dense!(py.W1, jl.message_mlp.layer_1)
    sync_dense!(py.W2, jl.message_mlp.layer_2)
    sync_dense!(py.W3, jl.message_mlp.layer_3)
    sync_layernorm!(py.norm1, jl.norm1)
    sync_layernorm!(py.norm2, jl.norm2)
    sync_dense!(py.dense.W_in, jl.ff_mlp.layer_1)
    sync_dense!(py.dense.W_out, jl.ff_mlp.layer_2)
end

function sync_edge_projection!(py::PyObject, jl::NamedTuple)
    sync_dense!(py.embeddings.linear, jl.pos_proj)
    sync_dense!(py.edge_embedding, jl.edge_proj)
    sync_layernorm!(py.norm_edges, jl.norm)
end

function sync_model!(py::PyObject, jl_ps::NamedTuple)
    sync_edge_projection!(py.features, jl_ps.edge_projection)
    sync_dense!(py.W_e, jl_ps.W_e)
    copy_jl_ps_to_py!(py.W_s.weight, collect(jl_ps.W_s.weight'))
    for i in 1:length(jl_ps.encoder)
        sync_enc_layer!(py.encoder_layers[i], jl_ps.encoder[Symbol("layer_$i")])
    end
    for i in 1:length(jl_ps.decoder)
        sync_dec_layer!(py.decoder_layers[i], jl_ps.decoder[Symbol("layer_$i")])
    end
    sync_dense!(py.W_out, jl_ps.W_out)
end
