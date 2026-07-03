# Benchmark src/utils/nn_ops.jl — gather / k-NN vs PyTorch equivalents.
if !@isdefined(TEST_SETUP_LOADED)
    let d = @__DIR__
        while !isfile(joinpath(d, "testsetup.jl")) && d != dirname(d); d = dirname(d); end
        include(joinpath(d, "testsetup.jl"))
    end
end

println("\n== nn_ops ==")
let K = 30, B = 1, C = 128
    for N in (100, 200)
        inp = make_input(N, B; K)
        CA = backbone_atoms_with_cb(inp.X).CA
        E = get_knn_indices(CA, inp.mask, K)
        node = randn(Float32, C, N, B)
        node_py = to_py(permutedims(node, (3, 2, 1))); E_py = to_py(permutedims(E, (3, 2, 1)) .- 1)
        CA_py = to_py(permutedims(CA, (3, 2, 1)))
        # reference-Julia layouts (B=1): nodes (N,C), edges (N,K), CA (N,3)
        node_ref = permutedims(node[:, :, 1], (2, 1)); E_ref = permutedims(E[:, :, 1], (2, 1))
        CA_ref = permutedims(CA[:, :, 1], (2, 1)); mask_ref = Float32.(inp.mask[:, 1])
        bench_row("N=$N gather_neighbors", () -> gather_neighbors(node, E);
                  RefJulia=() -> RefMPNN.gather_nodes_by_edge(node_ref, E_ref),
                  PyTorch=() -> mpnn_utils.gather_nodes(node_py, E_py))
        bench_row("N=$N get_knn_indices", () -> get_knn_indices(CA, inp.mask, K);
                  RefJulia=() -> RefMPNN.edge_index_from_ca(CA_ref, mask_ref; top_k=K),
                  PyTorch=() -> torch.topk(torch.cdist(CA_py, CA_py), K, dim=2, largest=false))
    end
end
