module Alphabet

using OneHotArrays

const MPNN_ALPHABET = "ACDEFGHIKLMNPQRSTVWYX"
const AF_ALPHABET = "ARNDCQEGHILKMFPSTWYVX"

function _alphabet_permutation(from_alphabet::AbstractString, to_alphabet::AbstractString)
    from_chars = collect(from_alphabet)
    perm = Int[]
    for aa in to_alphabet
        idx = findfirst(==(aa), from_chars)
        idx === nothing && throw(ArgumentError("amino acid '$aa' not found in source alphabet"))
        push!(perm, idx)
    end
    return perm
end

const AF_TO_MPNN = _alphabet_permutation(AF_ALPHABET, MPNN_ALPHABET)
const MPNN_TO_AF = _alphabet_permutation(MPNN_ALPHABET, AF_ALPHABET)


function one_hot_aa(indices::AbstractArray{<:Integer}, depth::Integer = 21; T = Float32)
    # indices: (N, B) -> OneHotArray(depth, N, B)
    return OneHotArray(indices, depth)
end

end # module
