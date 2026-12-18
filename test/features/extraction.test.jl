# Tests for src/features/extraction.jl — feature builders, parity vs PyTorch + type-stability.
if !@isdefined(TEST_SETUP_LOADED)
    let d = @__DIR__
        while !isfile(joinpath(d, "testsetup.jl")) && d != dirname(d); d = dirname(d); end
        include(joinpath(d, "testsetup.jl"))
    end
end

@testset "extraction" begin
    N, B, K = 10, 3, 8
    rng = Random.default_rng(); Random.seed!(rng, 42)
    X = randn(rng, Float32, 3, 4, N, B)
    mask = trues(N, B)
    residue_idx = stack([collect(1:N) for _ in 1:B], dims=2)
    chain_idx = ones(Int, N, B); chain_idx[div(N, 2)+1:end, :] .= 2
    atoms = backbone_atoms_with_cb(X)
    E_idx = get_knn_indices(atoms.CA, mask, K)

    @testset "Cα quaternion near a half turn" begin
        c = nextfloat(-1f0)
        s = sqrt((1f0 - c) * (1f0 + c))
        R = Float32[1 0 0; 0 c -s; 0 s c]
        q = LuxProteinMPNN._quaternion(R, 1f-12)
        @test q isa NTuple{4,Float32}
        @test q[4] ≈ sqrt((1f0 + c) / 2f0)
    end

    @testset "backbone_atoms_with_cb vs PyTorch" begin
        atoms_py = py"compute_cb_atoms"(to_py(permutedims(X, (4, 3, 2, 1))))
        for a in ("N", "CA", "C", "O", "CB")
            @test getfield(atoms, Symbol(a)) ≈ permutedims(atoms_py[a].detach().numpy(), (3, 2, 1))
        end
        @test_nowarn @inferred backbone_atoms_with_cb(X)
    end

    @testset "rbf_encode vs PyTorch" begin
        D = rand(rng, Float32, K, N, B)
        rbf = rbf_encode(D, 2.0f0, 22.0f0, 16)
        rbf_py = permutedims(py"rbf_encode_standalone"(to_py(permutedims(D, (3, 2, 1))), 16, 2.0, 22.0, 16).detach().numpy(), (4, 3, 2, 1))
        @test rbf ≈ rbf_py
        @test size(rbf) == (16, K, N, B)
    end

    @testset "positional_buckets vs PyTorch" begin
        offset = rand(rng, -30:30, K, N, B); chain_mask = rand(rng, 0:1, K, N, B)
        buckets = positional_buckets(offset, chain_mask)
        buckets_py = permutedims(py"py_positional_buckets"(to_py(permutedims(offset, (3, 2, 1))), to_py(permutedims(chain_mask, (3, 2, 1)))).detach().numpy(), (3, 2, 1))
        @test buckets == buckets_py
    end

    @testset "positional_onehot vs one_hot" begin
        buckets = rand(rng, 0:65, K, N, B)
        oh = positional_onehot(buckets)
        oh_py = permutedims(F.one_hot(to_py(permutedims(buckets, (3, 2, 1))).to(torch.int64), num_classes=66).detach().numpy(), (4, 3, 2, 1))
        @test oh ≈ oh_py
        @test all(sum(oh, dims=1) .== 1)
    end

    @testset "mask_attend_from_mask vs gather_nodes" begin
        ma = mask_attend_from_mask(mask, E_idx)
        E_py = to_py(permutedims(E_idx, (3, 2, 1)) .- 1)
        ma_py = permutedims(mpnn_utils.gather_nodes(to_py(Float32.(mask')).unsqueeze(-1), E_py).squeeze(-1).detach().numpy(), (3, 2, 1))
        @test Float32.(ma) ≈ ma_py
    end

    @testset "composite features (shape/constraints)" begin
        pos = get_positional_features(residue_idx, chain_idx, E_idx)
        @test size(pos) == (66, K, N, B)
        @test sum(pos, dims=1) ≈ ones(1, K, N, B)
        rbf_full = coordinate_rbf_features(atoms, E_idx; D_count=16)
        @test size(rbf_full) == (16 * 25, K, N, B)
        @test all(0 .≤ rbf_full .≤ 1)
        feats = protein_mpnn_features(ProteinMPNNInput(X, mask, residue_idx, chain_idx, nothing), K)
        @test size(feats.E_idx) == (K, N, B)
    end

    @testset "type stability" begin
        @test_nowarn @inferred coordinate_rbf_features(atoms, E_idx; D_count=16)
        @test_nowarn @inferred get_positional_features(residue_idx, chain_idx, E_idx)
    end
end
