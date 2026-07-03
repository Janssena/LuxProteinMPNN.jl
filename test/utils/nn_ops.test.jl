# Tests for src/utils/nn_ops.jl — message-passing primitives, parity vs PyTorch + type-stability.
if !@isdefined(TEST_SETUP_LOADED)
    let d = @__DIR__
        while !isfile(joinpath(d, "testsetup.jl")) && d != dirname(d); d = dirname(d); end
        include(joinpath(d, "testsetup.jl"))
    end
end

@testset "nn_ops" begin
    N, B, K, C = 10, 1, 8, 11
    rng = Random.default_rng(); Random.seed!(rng, 42)
    X = randn(rng, Float32, 3, 4, N, B)
    mask = trues(N, B)
    CA = backbone_atoms_with_cb(X).CA
    E_idx = get_knn_indices(CA, mask, K)

    @testset "pairwise_distances vs torch.cdist" begin
        dist = pairwise_distances(CA, CA)
        CA_py = to_py(permutedims(CA, (3, 2, 1)))
        dist_py = permutedims(torch.cdist(CA_py, CA_py).detach().numpy(), (3, 2, 1))
        @test dist ≈ dist_py
        @test_nowarn @inferred pairwise_distances(CA, CA)
    end

    @testset "get_knn_indices vs torch.topk" begin
        CA_py = to_py(permutedims(CA, (3, 2, 1)))
        top = torch.topk(torch.cdist(CA_py, CA_py), K, dim=2, largest=false)
        E_py = permutedims(top[2].detach().numpy(), (3, 2, 1)) .+ 1
        @test E_idx == E_py
        @test size(E_idx) == (K, N, B)
    end

    @testset "gather_neighbors vs gather_nodes" begin
        node = randn(rng, Float32, C, N, B)
        g = gather_neighbors(node, E_idx)
        node_py = to_py(permutedims(node, (3, 2, 1)))
        E_py = to_py(permutedims(E_idx, (3, 2, 1)) .- 1)
        g_py = permutedims(mpnn_utils.gather_nodes(node_py, E_py).detach().numpy(), (4, 3, 2, 1))
        @test g ≈ g_py
        @test size(g) == (C, K, N, B)
        @test_nowarn @inferred gather_neighbors(node, E_idx)
    end

    @testset "repeat_node_features vs expand" begin
        node = randn(rng, Float32, C, N, B)
        r = repeat_node_features(node, K)
        node_py = to_py(permutedims(node, (3, 2, 1)))
        r_py = permutedims(node_py.unsqueeze(2).expand(-1, -1, K, -1).detach().numpy(), (4, 3, 2, 1))
        @test r ≈ r_py
        @test_nowarn @inferred repeat_node_features(node, K)
    end

    @testset "rowwise_cross" begin
        b = randn(rng, Float32, 3, N, B); c = randn(rng, Float32, 3, N, B)
        cr = rowwise_cross(b, c)
        @test size(cr) == (3, N, B)
        @test all(isfinite, cr)
        @test_nowarn @inferred rowwise_cross(b, c)
    end
end
