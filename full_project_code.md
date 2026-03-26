# Project Source Code Summary

## File: codes/Manifest.toml
```julia
# This file is machine-generated - editing it directly is not advised

julia_version = "1.11.5"
manifest_format = "2.0"
project_hash = "24f2534e989336e89b3fc9a81f2d8763025f15d5"

[[deps.AbstractFFTs]]
deps = ["LinearAlgebra"]
git-tree-sha1 = "d92ad398961a3ed262d8bf04a1a2b8340f915fef"
uuid = "621f4979-c628-5d54-868e-fcf4e3e8185c"
version = "1.5.0"

    [deps.AbstractFFTs.extensions]
    AbstractFFTsChainRulesCoreExt = "ChainRulesCore"
    AbstractFFTsTestExt = "Test"

    [deps.AbstractFFTs.weakdeps]
    ChainRulesCore = "d360d2e6-b24c-11e9-a2a3-2a2ae2dbcce4"
    Test = "8dfed614-e22c-5e08-85e1-65c5234f0b40"

[[deps.AbstractTrees]]
git-tree-sha1 = "2d9c9a55f9c93e8887ad391fbae72f8ef55e1177"
uuid = "1520ce14-60c1-5f80-bbc7-55ef81b5835c"
version = "0.4.5"

[[deps.ArgTools]]
uuid = "0dad84c5-d112-42e6-8d28-ef12dabb789f"
version = "1.1.2"

[[deps.Artifacts]]
uuid = "56f22d72-fd6d-98f1-02f0-08ddc0907c33"
version = "1.11.0"

[[deps.Base64]]
uuid = "2a0f44e3-6c83-55bd-87e4-b1978d98bd5f"
version = "1.11.0"

[[deps.ChunkCodecCore]]
git-tree-sha1 = "51f4c10ee01bda57371e977931de39ee0f0cdb3e"
uuid = "0b6fb165-00bc-4d37-ab8b-79f91016dbe1"
version = "1.0.0"

[[deps.ChunkCodecLibZlib]]
deps = ["ChunkCodecCore", "Zlib_jll"]
git-tree-sha1 = "cee8104904c53d39eb94fd06cbe60cb5acde7177"
uuid = "4c0bbee4-addc-4d73-81a0-b6caacae83c8"
version = "1.0.0"

[[deps.ChunkCodecLibZstd]]
deps = ["ChunkCodecCore", "Zstd_jll"]
git-tree-sha1 = "34d9873079e4cb3d0c62926a225136824677073f"
uuid = "55437552-ac27-4d47-9aa3-63184e8fd398"
version = "1.0.0"

[[deps.CompilerSupportLibraries_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "e66e0078-7015-5450-92f7-15fbd957f2ae"
version = "1.1.1+0"

[[deps.Dates]]
deps = ["Printf"]
uuid = "ade2ca70-3891-5945-98fb-dc099432e06a"
version = "1.11.0"

[[deps.Downloads]]
deps = ["ArgTools", "FileWatching", "LibCURL", "NetworkOptions"]
uuid = "f43a241f-c20a-4ad4-852c-f6b1247861c6"
version = "1.6.0"

[[deps.ExprTools]]
git-tree-sha1 = "27415f162e6028e81c72b82ef756bf321213b6ec"
uuid = "e2ba6199-217a-4e67-a87a-7c52f15ade04"
version = "0.1.10"

[[deps.FFTW]]
deps = ["AbstractFFTs", "FFTW_jll", "Libdl", "LinearAlgebra", "MKL_jll", "Preferences", "Reexport"]
git-tree-sha1 = "97f08406df914023af55ade2f843c39e99c5d969"
uuid = "7a1cc6ca-52ef-59f5-83cd-3a7055c09341"
version = "1.10.0"

[[deps.FFTW_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "6d6219a004b8cf1e0b4dbe27a2860b8e04eba0be"
uuid = "f5851436-0d7a-5f13-b9de-f02708fd171a"
version = "3.3.11+0"

[[deps.FileIO]]
deps = ["Pkg", "Requires", "UUIDs"]
git-tree-sha1 = "d60eb76f37d7e5a40cc2e7c36974d864b82dc802"
uuid = "5789e2e9-d7fb-5bc7-8068-2c6fae9b9549"
version = "1.17.1"

    [deps.FileIO.extensions]
    HTTPExt = "HTTP"

    [deps.FileIO.weakdeps]
    HTTP = "cd3eb016-35fb-5094-929b-558a96fad6f3"

[[deps.FileWatching]]
uuid = "7b1f6079-737a-58dc-b8bc-7a2ca5c1b5ee"
version = "1.11.0"

[[deps.HalfIntegers]]
git-tree-sha1 = "9c3149243abb5bc0bad0431d6c4fcac0f4443c7c"
uuid = "f0d1745a-41c9-11e9-1dd9-e5d34d218721"
version = "1.6.0"

[[deps.HashArrayMappedTries]]
git-tree-sha1 = "2eaa69a7cab70a52b9687c8bf950a5a93ec895ae"
uuid = "076d061b-32b6-4027-95e0-9a2c6f6d7e74"
version = "0.2.0"

[[deps.IntegerMathUtils]]
git-tree-sha1 = "4c1acff2dc6b6967e7e750633c50bc3b8d83e617"
uuid = "18e54dd8-cb9d-406c-a71d-865a43cbb235"
version = "0.1.3"

[[deps.IntelOpenMP_jll]]
deps = ["Artifacts", "JLLWrappers", "LazyArtifacts", "Libdl"]
git-tree-sha1 = "ec1debd61c300961f98064cfb21287613ad7f303"
uuid = "1d5cc7b8-4909-519e-a0f8-d0f5ad9712d0"
version = "2025.2.0+0"

[[deps.InteractiveUtils]]
deps = ["Markdown"]
uuid = "b77e0a4c-d291-57a0-90e8-8db25a27a240"
version = "1.11.0"

[[deps.JLD2]]
deps = ["ChunkCodecLibZlib", "ChunkCodecLibZstd", "FileIO", "MacroTools", "Mmap", "OrderedCollections", "PrecompileTools", "ScopedValues"]
git-tree-sha1 = "8f8ff711442d1f4cfc0d86133e7ee03d62ec9b98"
uuid = "033835bb-8acc-5ee8-8aae-3f567f8a3819"
version = "0.6.3"

    [deps.JLD2.extensions]
    UnPackExt = "UnPack"

    [deps.JLD2.weakdeps]
    UnPack = "3a884ed6-31ef-47d7-9d2a-63182c4928ed"

[[deps.JLLWrappers]]
deps = ["Artifacts", "Preferences"]
git-tree-sha1 = "0533e564aae234aff59ab625543145446d8b6ec2"
uuid = "692b3bcd-3c85-4b1f-b108-f13ce0eb3210"
version = "1.7.1"

[[deps.LRUCache]]
git-tree-sha1 = "5519b95a490ff5fe629c4a7aa3b3dfc9160498b3"
uuid = "8ac3fa9e-de4c-5943-b1dc-09c6b5f20637"
version = "1.6.2"
weakdeps = ["Serialization"]

    [deps.LRUCache.extensions]
    SerializationExt = ["Serialization"]

[[deps.LatticeUtilities]]
deps = ["FFTW", "LinearAlgebra", "Printf", "StaticArrays", "Test"]
git-tree-sha1 = "96f352fe5c8c2eed1b2a45806568cc2e4b40c321"
uuid = "33fcf0eb-3ae3-43db-bfbc-1d92a3639bd1"
version = "2.0.7"

[[deps.LazyArtifacts]]
deps = ["Artifacts", "Pkg"]
uuid = "4af54fe1-eca0-43a8-85a7-787d91b784e3"
version = "1.11.0"

[[deps.LibCURL]]
deps = ["LibCURL_jll", "MozillaCACerts_jll"]
uuid = "b27032c2-a3e7-50c8-80cd-2d36dbcbfd21"
version = "0.6.4"

[[deps.LibCURL_jll]]
deps = ["Artifacts", "LibSSH2_jll", "Libdl", "MbedTLS_jll", "Zlib_jll", "nghttp2_jll"]
uuid = "deac9b47-8bc7-5906-a0fe-35ac56dc84c0"
version = "8.6.0+0"

[[deps.LibGit2]]
deps = ["Base64", "LibGit2_jll", "NetworkOptions", "Printf", "SHA"]
uuid = "76f85450-5226-5b5a-8eaa-529ad045b433"
version = "1.11.0"

[[deps.LibGit2_jll]]
deps = ["Artifacts", "LibSSH2_jll", "Libdl", "MbedTLS_jll"]
uuid = "e37daf67-58a4-590a-8e99-b0245dd2ffc5"
version = "1.7.2+0"

[[deps.LibSSH2_jll]]
deps = ["Artifacts", "Libdl", "MbedTLS_jll"]
uuid = "29816b5a-b9ab-546f-933c-edad1886dfa8"
version = "1.11.0+1"

[[deps.Libdl]]
uuid = "8f399da3-3557-5675-b5ff-fb832c97cbdb"
version = "1.11.0"

[[deps.LinearAlgebra]]
deps = ["Libdl", "OpenBLAS_jll", "libblastrampoline_jll"]
uuid = "37e2e46d-f89d-539d-b4ee-838fcccc9c8e"
version = "1.11.0"

[[deps.Logging]]
uuid = "56ddb016-857b-54e1-b83d-db4d58db5568"
version = "1.11.0"

[[deps.MKL_jll]]
deps = ["Artifacts", "IntelOpenMP_jll", "JLLWrappers", "LazyArtifacts", "Libdl", "oneTBB_jll"]
git-tree-sha1 = "282cadc186e7b2ae0eeadbd7a4dffed4196ae2aa"
uuid = "856f044c-d86e-5d09-b602-aeab76dc8ba7"
version = "2025.2.0+0"

[[deps.MacroTools]]
git-tree-sha1 = "1e0228a030642014fe5cfe68c2c0a818f9e3f522"
uuid = "1914dd2f-81c6-5fcd-8719-6d5c9610ff09"
version = "0.5.16"

[[deps.Markdown]]
deps = ["Base64"]
uuid = "d6f4376e-aef5-505a-96c1-9c027394607a"
version = "1.11.0"

[[deps.MbedTLS_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "c8ffd9c3-330d-5841-b78e-0817d7145fa1"
version = "2.28.6+0"

[[deps.Mmap]]
uuid = "a63ad114-7e13-5084-954f-fe012c677804"
version = "1.11.0"

[[deps.MozillaCACerts_jll]]
uuid = "14a3606d-f60d-562e-9121-12d972cd8159"
version = "2023.12.12"

[[deps.NetworkOptions]]
uuid = "ca575930-c2e3-43a9-ace4-1e988b2c1908"
version = "1.2.0"

[[deps.OpenBLAS_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "Libdl"]
uuid = "4536629a-c528-5b80-bd46-f80d51c5b363"
version = "0.3.27+1"

[[deps.OrderedCollections]]
git-tree-sha1 = "05868e21324cede2207c6f0f466b4bfef6d5e7ee"
uuid = "bac558e1-5e72-5ebc-8fee-abe8a469f55d"
version = "1.8.1"

[[deps.PackageExtensionCompat]]
git-tree-sha1 = "fb28e33b8a95c4cee25ce296c817d89cc2e53518"
uuid = "65ce6f38-6b18-4e1d-a461-8949797d7930"
version = "1.0.2"
weakdeps = ["Requires", "TOML"]

[[deps.Pkg]]
deps = ["Artifacts", "Dates", "Downloads", "FileWatching", "LibGit2", "Libdl", "Logging", "Markdown", "Printf", "Random", "SHA", "TOML", "Tar", "UUIDs", "p7zip_jll"]
uuid = "44cfe95a-1eb2-52ea-b672-e2afdf69b78f"
version = "1.11.0"

    [deps.Pkg.extensions]
    REPLExt = "REPL"

    [deps.Pkg.weakdeps]
    REPL = "3fa0cd96-eef1-5676-8a61-b3b8758bbffb"

[[deps.PrecompileTools]]
deps = ["Preferences"]
git-tree-sha1 = "5aa36f7049a63a1528fe8f7c3f2113413ffd4e1f"
uuid = "aea7be01-6a6a-4083-8856-8a6e6704d82a"
version = "1.2.1"

[[deps.Preferences]]
deps = ["TOML"]
git-tree-sha1 = "0f27480397253da18fe2c12a4ba4eb9eb208bf3d"
uuid = "21216c6a-2e73-6563-6e65-726566657250"
version = "1.5.0"

[[deps.Primes]]
deps = ["IntegerMathUtils"]
git-tree-sha1 = "25cdd1d20cd005b52fc12cb6be3f75faaf59bb9b"
uuid = "27ebfcd6-29c5-5fa9-bf4b-fb8fc14df3ae"
version = "0.5.7"

[[deps.Printf]]
deps = ["Unicode"]
uuid = "de0858da-6303-5e67-8744-51eddeeeb8d7"
version = "1.11.0"

[[deps.PtrArrays]]
git-tree-sha1 = "1d36ef11a9aaf1e8b74dacc6a731dd1de8fd493d"
uuid = "43287f4e-b6f4-7ad1-bb20-aadabca52c3d"
version = "1.3.0"

[[deps.Random]]
deps = ["SHA"]
uuid = "9a3f8284-a2c9-5f02-9a11-845980a1fd5c"
version = "1.11.0"

[[deps.RationalRoots]]
git-tree-sha1 = "e5f5db699187a4810fda9181b34250deeedafd81"
uuid = "308eb6b3-cc68-5ff3-9e97-c3c4da4fa681"
version = "0.2.1"

[[deps.Reexport]]
git-tree-sha1 = "45e428421666073eab6f2da5c9d310d99bb12f9b"
uuid = "189a3867-3050-52da-a836-e630ba90ab69"
version = "1.2.2"

[[deps.Requires]]
deps = ["UUIDs"]
git-tree-sha1 = "62389eeff14780bfe55195b7204c0d8738436d64"
uuid = "ae029012-a4dd-5104-9daa-d747884805df"
version = "1.3.1"

[[deps.SHA]]
uuid = "ea8e919c-243c-51af-8825-aaa63cd721ce"
version = "0.7.0"

[[deps.ScopedValues]]
deps = ["HashArrayMappedTries", "Logging"]
git-tree-sha1 = "c3b2323466378a2ba15bea4b2f73b081e022f473"
uuid = "7e506255-f358-4e82-b7e4-beb19740aa63"
version = "1.5.0"

[[deps.Serialization]]
uuid = "9e88b42a-f829-5b0c-bbe9-9e923198166b"
version = "1.11.0"

[[deps.StaticArrays]]
deps = ["LinearAlgebra", "PrecompileTools", "Random", "StaticArraysCore"]
git-tree-sha1 = "eee1b9ad8b29ef0d936e3ec9838c7ec089620308"
uuid = "90137ffa-7385-5640-81b9-e52037218182"
version = "1.9.16"

    [deps.StaticArrays.extensions]
    StaticArraysChainRulesCoreExt = "ChainRulesCore"
    StaticArraysStatisticsExt = "Statistics"

    [deps.StaticArrays.weakdeps]
    ChainRulesCore = "d360d2e6-b24c-11e9-a2a3-2a2ae2dbcce4"
    Statistics = "10745b16-79ce-11e8-11f9-7d13ad32a3b2"

[[deps.StaticArraysCore]]
git-tree-sha1 = "6ab403037779dae8c514bad259f32a447262455a"
uuid = "1e83bf80-4336-4d27-bf5d-d5a4f845583c"
version = "1.4.4"

[[deps.Strided]]
deps = ["LinearAlgebra", "StridedViews", "TupleTools"]
git-tree-sha1 = "c2e72c33ac8871d104901db736aecb36b223f10c"
uuid = "5e0ebb24-38b0-5f93-81fe-25c709ecae67"
version = "2.3.2"

[[deps.StridedViews]]
deps = ["LinearAlgebra", "PackageExtensionCompat"]
git-tree-sha1 = "425158c52aa58d42593be6861befadf8b2541e9b"
uuid = "4db3bf67-4bd7-4b4e-b153-31dc3fb37143"
version = "0.4.1"

    [deps.StridedViews.extensions]
    StridedViewsCUDAExt = "CUDA"
    StridedViewsPtrArraysExt = "PtrArrays"

    [deps.StridedViews.weakdeps]
    CUDA = "052768ef-5323-5732-b1bb-66c8b64840ba"
    PtrArrays = "43287f4e-b6f4-7ad1-bb20-aadabca52c3d"

[[deps.TOML]]
deps = ["Dates"]
uuid = "fa267f1f-6049-4f14-aa54-33bafae1ed76"
version = "1.0.3"

[[deps.Tar]]
deps = ["ArgTools", "SHA"]
uuid = "a4e569a6-e804-4fa4-b0f3-eef7a1d5b13e"
version = "1.10.0"

[[deps.TensorKit]]
deps = ["LRUCache", "LinearAlgebra", "PackageExtensionCompat", "Random", "Strided", "TensorKitSectors", "TensorOperations", "TupleTools", "VectorInterface"]
git-tree-sha1 = "7dcc9b930c39c05e257f74730e9100fe9a433687"
uuid = "07d1fe3e-3e46-537d-9eac-e9e13d0d4cec"
version = "0.14.9"

    [deps.TensorKit.extensions]
    TensorKitChainRulesCoreExt = "ChainRulesCore"
    TensorKitFiniteDifferencesExt = "FiniteDifferences"

    [deps.TensorKit.weakdeps]
    ChainRulesCore = "d360d2e6-b24c-11e9-a2a3-2a2ae2dbcce4"
    FiniteDifferences = "26cc04aa-876d-5657-8c51-4c34ba976000"

[[deps.TensorKitSectors]]
deps = ["HalfIntegers", "LinearAlgebra", "TensorOperations", "WignerSymbols"]
git-tree-sha1 = "c89a788b6fe847d4ed76713c61c05c17533c1a60"
uuid = "13a9c161-d5da-41f0-bcbd-e1a08ae0647f"
version = "0.1.7"

[[deps.TensorOperations]]
deps = ["LRUCache", "LinearAlgebra", "PackageExtensionCompat", "PrecompileTools", "Preferences", "PtrArrays", "Strided", "StridedViews", "TupleTools", "VectorInterface"]
git-tree-sha1 = "874d1dfcb9f444c750928cf4e4556098c05f88c5"
uuid = "6aa20fa7-93e2-5fca-9bc0-fbd0db3c71a2"
version = "5.3.1"

    [deps.TensorOperations.extensions]
    TensorOperationsBumperExt = "Bumper"
    TensorOperationsChainRulesCoreExt = "ChainRulesCore"
    TensorOperationscuTENSORExt = ["cuTENSOR", "CUDA"]

    [deps.TensorOperations.weakdeps]
    Bumper = "8ce10254-0962-460f-a3d8-1f77fea1446e"
    CUDA = "052768ef-5323-5732-b1bb-66c8b64840ba"
    ChainRulesCore = "d360d2e6-b24c-11e9-a2a3-2a2ae2dbcce4"
    cuTENSOR = "011b41b2-24ef-40a8-b3eb-fa098493e9e1"

[[deps.Test]]
deps = ["InteractiveUtils", "Logging", "Random", "Serialization"]
uuid = "8dfed614-e22c-5e08-85e1-65c5234f0b40"
version = "1.11.0"

[[deps.TimerOutputs]]
deps = ["ExprTools", "Printf"]
git-tree-sha1 = "3748bd928e68c7c346b52125cf41fff0de6937d0"
uuid = "a759f4b9-e2f1-59dc-863e-4aeb61b1ea8f"
version = "0.5.29"

    [deps.TimerOutputs.extensions]
    FlameGraphsExt = "FlameGraphs"

    [deps.TimerOutputs.weakdeps]
    FlameGraphs = "08572546-2f56-4bcf-ba4e-bab62c3a3f89"

[[deps.TupleTools]]
git-tree-sha1 = "41e43b9dc950775eac654b9f845c839cd2f1821e"
uuid = "9d95972d-f1c8-5527-a6e0-b4b365fa01f6"
version = "1.6.0"

[[deps.UUIDs]]
deps = ["Random", "SHA"]
uuid = "cf7118a7-6976-5b1a-9a39-7adc72f591a4"
version = "1.11.0"

[[deps.Unicode]]
uuid = "4ec0a83e-493e-50e2-b9ac-8f72acf5a8f5"
version = "1.11.0"

[[deps.VectorInterface]]
deps = ["LinearAlgebra"]
git-tree-sha1 = "9166406dedd38c111a6574e9814be83d267f8aec"
uuid = "409d34a3-91d5-4945-b6ec-7529ddf182d8"
version = "0.5.0"

[[deps.WignerSymbols]]
deps = ["HalfIntegers", "LRUCache", "Primes", "RationalRoots"]
git-tree-sha1 = "960e5f708871c1d9a28a7f1dbcaf4e0ee34ee960"
uuid = "9f57e263-0b3d-5e2e-b1be-24f2bb48858b"
version = "2.0.0"

[[deps.Zlib_jll]]
deps = ["Libdl"]
uuid = "83775a58-1f1d-513f-b197-d71354ab007a"
version = "1.2.13+1"

[[deps.Zstd_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "446b23e73536f84e8037f5dce465e92275f6a308"
uuid = "3161d3a3-bdf6-5164-811a-617609db77b4"
version = "1.5.7+1"

[[deps.libblastrampoline_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "8e850b90-86db-534c-a0d3-1478176c7d93"
version = "5.11.0+0"

[[deps.nghttp2_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "8e850ede-7688-5339-a07c-302acd2aaf8d"
version = "1.59.0+0"

[[deps.oneTBB_jll]]
deps = ["Artifacts", "JLLWrappers", "LazyArtifacts", "Libdl"]
git-tree-sha1 = "1350188a69a6e46f799d3945beef36435ed7262f"
uuid = "1317d2d5-d96f-522e-a858-c73665f53c3e"
version = "2022.0.0+1"

[[deps.p7zip_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "3f19e933-33d8-53b3-aaab-bd5110c3b7a0"
version = "17.4.0+2"

```

---

## File: codes/Project.toml
```julia
[deps]
AbstractTrees = "1520ce14-60c1-5f80-bbc7-55ef81b5835c"
JLD2 = "033835bb-8acc-5ee8-8aae-3f567f8a3819"
LatticeUtilities = "33fcf0eb-3ae3-43db-bfbc-1d92a3639bd1"
Random = "9a3f8284-a2c9-5f02-9a11-845980a1fd5c"
TensorKit = "07d1fe3e-3e46-537d-9eac-e9e13d0d4cec"
TimerOutputs = "a759f4b9-e2f1-59dc-863e-4aeb61b1ea8f"

```

---

## File: codes/Triangular/main.jl
```julia
using TensorKit,Random
include("../src/iPEPS.jl")

Lx = 3
Ly = 3
Latt = XCPeriTria(Lx,Ly)
@save "Triangular/data/Latt_$(Lx)x$(Ly).jld2" Latt
Map = XCPeriTriaMapping(Latt)

D = 8

sualgo = SimpleUpdate(
    DynamicSU(3),
    truncdim(D) & truncbelow(1e-12),
    1e-4,
    1000,
    [1.,0.1,0.01,0.001],
    0.0,
    0.0
)

# for h in 4.3:0.1:4.7
params = (J1 = 1.0, J2 = 0.1, h = 0.0)

H = let LocalSpace = TrivialSpinOneHalf,H = Hamiltonian()
    addIntr2!(H, ineighbor(Latt), LocalSpace.SJ(params.J1 * diagm(ones(3))))
    addIntr2!(H, ineighbor(Latt;level = 2), LocalSpace.SJ(params.J2 * diagm(ones(3))))
    addIntr1!(H,1:length(Latt),params.h * LocalSpace.Sh(-[0,0,1]))
    # addIntr1!(H,1, LocalSpace.Sh(-[sqrt(3)/2,1/2,1]))
    initialize!(Map,H,ℂ^2)
end

ψ = LGState(Map)
initialize!(Map,ψ,ℂ^2)

SU!(ψ,H,sualgo)

# H = let LocalSpace = TrivialSpinOneHalf,H = Hamiltonian()
#     addIntr2!(H, ineighbor(Latt), LocalSpace.SJ(params.J1 * diagm(ones(3))))
#     addIntr2!(H, ineighbor(Latt;level = 2), LocalSpace.SJ(params.J2 * diagm(ones(3))))
#     addIntr1!(H,1:length(Latt),params.h * LocalSpace.Sh(-[0,0,1]))
#     initialize!(Map,H,ℂ^2)
# end

# sualgo.τs = [0.01,0.001]
# SU!(ψ,H,sualgo)


O = let obs = Observable(), LocalSpace = TrivialSpinOneHalf
    addObs1!(obs,1:length(Latt),LocalSpace.Sx)
    addObs1!(obs,1:length(Latt),LocalSpace.Sy)
    addObs1!(obs,1:length(Latt),LocalSpace.Sz)
    # addObs2!(obs,ineighbor(Latt),LocalSpace.SxSx)
    # addObs2!(obs,ineighbor(Latt),LocalSpace.SySy)
    # addObs2!(obs,ineighbor(Latt),LocalSpace.SzSz)
    initialize!(Latt,obs)
end

calObs!(O,ψ)
data = Dict(
    "Obs" => O.values,
    "E" => measure(ψ,H,sualgo.trunc),
)

@save "Triangular/data/data_$(Lx)x$(Ly)_$(D)_$(params).jld2" data
@save "Triangular/data/ψ_$(Lx)x$(Ly)_$(D)_$(params).jld2" ψ

data["E"]
# end

```

---

## File: codes/Triangular/main Ising.jl
```julia
using TensorKit,Random
include("../src/iPEPS.jl")

Lx = 3
Ly = 3
Latt = XCPeriTria(Lx,Ly)
dataname = "Triangular/data/new"
@save "$(dataname)/Latt_$(Lx)x$(Ly).jld2" Latt
Map = XCPeriTriaMapping(Latt)

D = 8

for h in 0.0
params = (Jxy = 0.070945945945946, Jz = 1.0, h = h)
sualgo = SimpleUpdate(
    DynamicSU(3),
    truncdim(D) & truncbelow(1e-12),
    1e-10,
    [500,1000,1000,1000],
    [1.,0.1,0.01,0.001],
    0, 0.0, 0.0,
    false
)

H = let LocalSpace = TrivialSpinOneHalf,H = Hamiltonian()
    addIntr2!(H, ineighbor(Latt), LocalSpace.SJ(diagm([params.Jxy,params.Jxy,params.Jz])))
    # addIntr2!(H, ineighbor(Latt;level = 2), LocalSpace.SJ(params.J2 * diagm(ones(3))))
    addIntr1!(H,1:length(Latt),params.h * LocalSpace.Sh(-[0,0,1]))
    # addIntr1!(H,1, LocalSpace.Sh(-[sqrt(3)/2,1/2,1]))
    initialize!(Map,H,ℂ^2)
end

ψ = LGState(Map)
initialize!(Map,ψ,ℂ^2)

SU!(ψ,H,sualgo)

# H = let LocalSpace = TrivialSpinOneHalf,H = Hamiltonian()
#     addIntr2!(H, ineighbor(Latt), LocalSpace.SJ(params.J1 * diagm(ones(3))))
#     addIntr2!(H, ineighbor(Latt;level = 2), LocalSpace.SJ(params.J2 * diagm(ones(3))))
#     addIntr1!(H,1:length(Latt),params.h * LocalSpace.Sh(-[0,0,1]))
#     initialize!(Map,H,ℂ^2)
# end

# sualgo.τs = [0.01,0.001]
# SU!(ψ,H,sualgo)


O = let obs = Observable(), LocalSpace = TrivialSpinOneHalf
    addObs1!(obs,1:length(Latt),LocalSpace.Sx)
    addObs1!(obs,1:length(Latt),LocalSpace.Sy)
    addObs1!(obs,1:length(Latt),LocalSpace.Sz)
    # addObs2!(obs,ineighbor(Latt),LocalSpace.SxSx)
    # addObs2!(obs,ineighbor(Latt),LocalSpace.SySy)
    # addObs2!(obs,ineighbor(Latt),LocalSpace.SzSz)
    initialize!(Latt,obs)
end

calObs!(O,ψ)
data = Dict(
    "Obs" => O.values,
    "E" => measure(ψ,H,sualgo.trunc),
)

@save "$(dataname)/data_$(Lx)x$(Ly)_$(D)_$(params).jld2" data
@save "$(dataname)/ψ_$(Lx)x$(Ly)_$(D)_$(params).jld2" ψ

data["E"]
end
# end

```

---

## File: codes/Triangular/main XXZ.jl
```julia
using TensorKit,Random
include("../src/iPEPS.jl")

Lx = 3
Ly = 3
Latt = XCPeriTria(Lx,Ly)
@save "Triangular/data/Latt_$(Lx)x$(Ly).jld2" Latt
Map = XCPeriTriaMapping(Latt)
# for h in 0.2:0.4:5.0
params = (Jxy = 1.0, Jz = 1.68, h = 0.0)

H = let LocalSpace = TrivialSpinOneHalf,H = Hamiltonian()
    addIntr2!(H, ineighbor(Latt), LocalSpace.SJ(diagm([params.Jxy,params.Jxy,params.Jz])))
    addIntr1!(H,1:length(Latt),params.h * LocalSpace.Sh(-[0,0,1]))
    addIntr1!(H,1,100 * LocalSpace.Sh(-[0,0,1]))
    initialize!(Map,H,ℂ^2)
end

ψ = LGState(Map)
initialize!(Map,ψ,ℂ^2)

D = 3

sualgo = SimpleUpdate(
    truncdim(D) & truncbelow(1e-12),
    1e-4,
    2000,
    [0.1,],
    0.0,
    0.0
)


SU!(ψ,H,sualgo)

H = let LocalSpace = TrivialSpinOneHalf,H = Hamiltonian()
    addIntr2!(H, ineighbor(Latt), LocalSpace.SJ(diagm([params.Jxy,params.Jxy,params.Jz])))
    addIntr1!(H,1:length(Latt),params.h * LocalSpace.Sh(-[0,0,1]))
    initialize!(Map,H,ℂ^2)
end

sualgo.τs = [0.01,0.001]
SU!(ψ,H,sualgo)


O = let obs = Observable(), LocalSpace = TrivialSpinOneHalf
    addObs1!(obs,1:length(Latt),LocalSpace.Sx)
    addObs1!(obs,1:length(Latt),LocalSpace.Sy)
    addObs1!(obs,1:length(Latt),LocalSpace.Sz)
    # addObs2!(obs,ineighbor(Latt),LocalSpace.SxSx)
    # addObs2!(obs,ineighbor(Latt),LocalSpace.SySy)
    # addObs2!(obs,ineighbor(Latt),LocalSpace.SzSz)
    initialize!(Latt,obs)
end

calObs!(O,ψ)
data = Dict(
    "Obs" => O.values,
    "E" => measure(ψ,H,sualgo.trunc),
)

@save "Triangular/data/data_$(Lx)x$(Ly)_$(D)_$(params).jld2" data
@save "Triangular/data/ψ_$(Lx)x$(Ly)_$(D)_$(params).jld2" ψ

data["E"]
# end

```

---

## File: codes/Square/main.jl
```julia
using TensorKit,Random
include("../src/iPEPS.jl")
dataname = "Square/data/test"
Lx = 2
Ly = 2
Latt = PeriSqua(Lx,Ly)
@save "$(dataname)/Latt_$(Lx)x$(Ly).jld2" Latt
Map = PeriSquaMapping(Latt)

D = 2

sualgo = SimpleUpdate(
    DynamicSU(3),
    truncdim(D) & truncbelow(1e-12),
    1e-4,
    1000,
    [1.0,0.1,0.01,0.001],
    0.0,
    0.0
)

# for h in 4.4:0.2:4.6
params = (J1 = 1.0, J2 = 0.0, h = 0.0)

H = let LocalSpace = TrivialSpinOneHalf,H = Hamiltonian()
    addIntr2!(H, ineighbor(Latt), LocalSpace.SJ(params.J1 * diagm(ones(3))))
    addIntr2!(H, ineighbor(Latt;level = 2), LocalSpace.SJ(params.J2 * diagm(ones(3))))
    # addIntr2!(H, ineighbor(Latt;level = 4), LocalSpace.SJ(params.J2 * diagm(ones(3))))
    addIntr1!(H,1:length(Latt),- params.h * LocalSpace.Sh([0,0,1]))
    @time initialize!(Map,H,ℂ^2)
end

ψ = LGState(Map)
initialize!(Map,ψ,ℂ^2)

# merge_λ!(ψ)

# _check_λ_index(ψ)

SU!(ψ,H,sualgo)
# measure(ψ,H,sualgo)

# H = let LocalSpace = TrivialSpinOneHalf,H = Hamiltonian()
#     addIntr2!(H, ineighbor(Latt), LocalSpace.SJ(params.J1 * diagm(ones(3))))
#     # addIntr2!(H, ineighbor(Latt;level = 2), LocalSpace.SJ(params.J2 * diagm(ones(3))))
#     initialize!(Map,H,ℂ^2)
# end

# sualgo.τs = [0.01,0.001]
# SU!(ψ,H,sualgo)


O = let obs = Observable(), LocalSpace = TrivialSpinOneHalf
    addObs1!(obs,1:length(Latt),LocalSpace.Sx)
    addObs1!(obs,1:length(Latt),LocalSpace.Sy)
    addObs1!(obs,1:length(Latt),LocalSpace.Sz)
    # addObs2!(obs,ineighbor(Latt),LocalSpace.SxSx)
    # addObs2!(obs,ineighbor(Latt),LocalSpace.SySy)
    # addObs2!(obs,ineighbor(Latt),LocalSpace.SzSz)
    initialize!(Map,obs)
end

calObs!(O,ψ)
data = Dict(
    "Obs" => O.values,
    "E" => measure(ψ,H,sualgo.trunc),
)

@save "$(dataname)/data_$(Lx)x$(Ly)_$(D)_$(params).jld2" data
@save "$(dataname)/ψ_$(Lx)x$(Ly)_$(D)_$(params).jld2" ψ

data["E"]
# end
```

---

## File: codes/Square/plot_pattern.jl
```julia
include("../src/iPEPS.jl")
dataname = "Square/data/test"

Lx = 2
Ly = 2
@load "$(dataname)/Latt_$(Lx)x$(Ly).jld2" Latt

D = 6
params = (J1 = 1.0, J2 = 0.0, h = 0.0)

@load "$(dataname)/data_$(Lx)x$(Ly)_$(D)_$(params).jld2" data

Sx,Sy,Sz = map(x -> map(y -> data["Obs"][y][x], 1:length(Latt)),1:3)

figsize = (height = (Ly+1)*50, width = (Lx + 1)*50)

fig = Figure()
ax = Axis(fig[1,1];autolimitaspect = true,figsize...)

plotLatt!(ax,Latt;site = true,tplevel = (1,),sitelabel = false,
sitesize = 12*ones(length(Latt))
)

colors = get(colorschemes[:berlin],Sz,(-1/2,1/2))

for i in 1:length(Latt)
    arrowc!(ax,coordinate(Latt,i)...,1.5 *Sx[i],1.5 *Sz[i],linewidth = 3.0,color = colors[i])
end

Colorbar(fig[1,2],colormap = :bwr,colorrange = (-1/2,1/2),label = L"S_z")

resize_to_layout!(fig)
display(fig)

save("Square/figures/pattern_$(Lx)x$(Ly)_$(D)_$(params).png",fig)
save("Square/figures/pattern_$(Lx)x$(Ly)_$(D)_$(params).pdf",fig)

data["E"]
# Sx

```

---

## File: codes/Square/test.jl
```julia
using TensorKit

using TensorKit
using LinearAlgebra

using TensorKit
using LinearAlgebra

"""
    svd_dist_sq(S1::AbstractTensorMap, S2::AbstractTensorMap)

计算两个张量（支持对角张量 DiagonalTensorMap）之间的“距离”平方。
兼容 Symmetric (如 SU2) 和 Non-Symmetric (如 ComplexSpace) 情况。
"""
function Base.diff(S1::AbstractTensorMap, S2::AbstractTensorMap)
    dist_sq = 0.0
    
    # 1. 获取两个张量包含的所有量子数 (Sectors)
    # 使用 Set 进行快速查找 (O(1) lookup)
    secs1 = Set(blocksectors(S1))
    secs2 = Set(blocksectors(S2))
    
    # 取并集
    all_sectors = union(secs1, secs2)
    
    for c in all_sectors
        # 2. 检查 Sector 是否存在于各自的 Set 中
        b1_exists = c in secs1
        b2_exists = c in secs2
        
        if b1_exists && b2_exists
            b1 = block(S1, c)
            b2 = block(S2, c)
            dist_sq += _calc_block_dist(b1, b2)
            
        elseif b1_exists
            dist_sq += norm(block(S1, c))^2
        elseif b2_exists
            dist_sq += norm(block(S2, c))^2
        end
    end
    
    return dist_sq
end

# 辅助函数：计算两个 Block 之间的带 Padding 距离
function _calc_block_dist(b1::AbstractArray, b2::AbstractArray)
    # Case A: 两者都是 Vector (DiagonalTensorMap 的典型情况 - 奇异值)
    if b1 isa AbstractVector && b2 isa AbstractVector
        n1, n2 = length(b1), length(b2)
        n_min = min(n1, n2)
        
        # 两个向量在重叠部分的内积
        overlap = dot(view(b1, 1:n_min), view(b2, 1:n_min))
        
        return norm(b1)^2 + norm(b2)^2 - 2 * real(overlap)

    # Case B: 两者都是 Matrix (普通 TensorMap)
    elseif b1 isa AbstractMatrix && b2 isa AbstractMatrix
        r1, c1 = size(b1)
        r2, c2 = size(b2)
        r_min, c_min = min(r1, r2), min(c1, c2)
        
        # 两个矩阵在左上角重叠部分的内积
        overlap = dot(view(b1, 1:r_min, 1:c_min), view(b2, 1:r_min, 1:c_min))
        
        return norm(b1)^2 + norm(b2)^2 - 2 * real(overlap)
        
    else
        # Case C: 混合情况 (例如对角阵 vs 稠密阵)
        # 提取对角元进行计算
        v1 = b1 isa AbstractMatrix ? diag(b1) : b1
        v2 = b2 isa AbstractMatrix ? diag(b2) : b2
        return _calc_block_dist(v1, v2)
    end
end



A = tsvd(rand(ℂ^2⊗ℂ^2,ℂ^3))[2]
B = tsvd(rand(ℂ^2⊗ℂ^2,ℂ^2))[2]
Asu2 = tsvd(rand(Rep[SU₂](0 => 2, 1=> 2), Rep[SU₂](1/2 => 2, 3/2=> 2) ⊗ Rep[SU₂](1/2 => 2)))[2]
Bsu2 = tsvd(rand(Rep[SU₂](1/2 => 2, 3/2=> 2), Rep[SU₂](0 => 2, 1 => 2, 2=> 2) ⊗ Rep[SU₂](1/2 => 2)))[2]
Au1 = tsvd(rand(Rep[U₁](0 => 2, 1=> 2), Rep[U₁](1/2 => 2, 3/2=> 2) ⊗ Rep[U₁](1/2 => 2)))[2]
Bu1 = tsvd(rand(Rep[U₁](1/2 => 2, 3/2=> 2), Rep[U₁](0 => 2, 1 => 2, 2=> 2) ⊗ Rep[U₁](1/2 => 2)))[2]

diff(A,B)
diff(Asu2, Bsu2)
diff(Au1, Bu1)

```

---

## File: codes/Square/plot_MH.jl
```julia
include("../src/iPEPS.jl")

Lx = 2
Ly = 2
@load "Square/data/Latt_$(Lx)x$(Ly).jld2" Latt

D = 4
lsh = 0:0.2:4.6
lsSp = zeros(length(lsh))
for (i,h) in enumerate(lsh)
params = (J1 = 1.0, J2 = 0.0, h = h)

@load "Square/data/data_$(Lx)x$(Ly)_$(D)_$(params).jld2" data

Sx,Sy,Sz = map(x -> map(y -> data["Obs"][y][x], 1:length(Latt)),1:3)
lsSp[i] = (sum(Sz)) / length(Latt)
end

lsSp

figsize = (height = 200, width = 400)

fig = Figure()
ax = Axis(fig[1,1];figsize...,
yticks = 0:0.1:0.5,
xlabel = L"h",ylabel = L"\mathbf{S}\cdot \mathbf{\hat{h}}")

# lines!(ax,collect(extrema(lsh)),ones(2)/6,color = :grey,linestyle = :dash)
lines!(ax,lsh,lsSp,linewidth = 2,color = :red)

xlims!(ax,0,4.6)
ylims!(ax,0,0.51)

resize_to_layout!(fig)
display(fig)

save("Square/figures/MH_$(Lx)x$(Ly)_$(D)_$(params)_$(length(lsh)).png",fig)
save("Square/figures/MH_$(Lx)x$(Ly)_$(D)_$(params)_$(length(lsh)).pdf",fig)

# data["E"]
sum(Sz) / length(Latt)
lsSp
```

---

## File: codes/lab/group.jl
```julia
# 定义 Value 的类型别名：任意长度的 Tuple
const TaskPath = Tuple{Vararg{Tuple{Int64, Vector{Int64}}}}



# --- 测试用例 ---

# 构造一个字典，模拟张量网络中的任务
# Key: 任务ID (String 或 Int)
# Value: 涉及的物理索引路径 (模拟 Swap 路径或多体算符)
tasks_dict = Dict(
    "Task_1" => ((1, [0,0]), (2, [0,0]),(3,[1,1])),              # 占用 {1, 2}
    "Task_2" => ((3, [0,0]), (4, [1,0]), (5, [0,0])),  # 占用 {3, 4, 5} -> 可与 Task_1 并行
    "Task_3" => ((2, [0,0]), (3, [1,1])),              # 占用 {2, 3} -> 冲突 Task_1(2), 冲突 Task_2(3)
    "Task_4" => ((6, [0,0]), (1,[0,0])),                         # 占用 {6} -> 单体算符，完全无冲突
    "Task_5" => ((1, [1,1]), (4, [0,1]))               # 占用 {1, 4} -> 冲突 Task_1(1), 冲突 Task_2(4)
)

# 运行分类
batches = partition_dict_tasks(tasks_dict)

# 输出结果
println("并行批次规划结果 (共 $(length(batches)) 批):")
for (i, batch) in enumerate(batches)
    println("Batch $i: $batch")
end
```

---

## File: codes/lab/zygote grad.jl
```julia
using TensorKit, Zygote, LinearAlgebra
include("../src/iPEPS.jl")
# const SS = let pspace = Rep[SU₂](1/2 => 1)
#     AuxSpace = Rep[SU₂](1 => 1)
#     OpL = TensorMap(ones, Float64, pspace, AuxSpace ⊗ pspace) * sqrt(3) / 2.
#     OpR = permute(OpL', ((2,1), (3,)))
#     @tensor Op[-1,-2;-3,-4] ≔ OpL[-1,1,-3] * OpR[-2,1,-4]
# end

# 定义你原本的 Loss
function loss_fn_original(T)
    # 注意：tsvd 返回 (U,S,V)，我们需要取 [2] 才是 S
    # 如果你直接写 S=tsvd(...)，那 norm(S) 实际上是在求 (U,S,V) 三个张量整体的范数
    # 但结果也是趋向于 0
    # return real(@tensor T[1,2,3] * T'[3,1,2])
    # vals = tsvd(T, (1,2), (3,)) 
    # S = vals[2] 
    # # return real(@tensor S[1,2] * S'[2,1])
    # return norm(S) ^ 2
    H = TrivialSpinOneHalf.SS
    T′ = T / norm(T)
    return real(@tensor T′[1,2] * H[3,4,1,2] * T′'[3,4])
end

A = normalize(rand(ComplexF64, ℂ^2 ⊗ ℂ^2))
η = 0.1

println("Initial Loss: $(loss_fn_original(A))")

for i in 1:100
    val, grads = withgradient(loss_fn_original, A)
    global A -= η * grads[1]
    if i % 10 == 0
        println("Step $i: Loss = $val")
    end
end

println("Final Loss: $(loss_fn_original(A)) (Should be close to 0)")
```

---

## File: codes/lab/swap.jl
```julia
using TensorKit,Random
include("../src/iPEPS.jl")


# Lx = 2
# Ly = 2
# Latt = PeriSqua(Lx,Ly)


# phyLatt = ZZPeriHoneycomb(2,2)
# Map = ZZPeriHoneycombMapping(phyLatt)
# auxLatt = Map.auxLatt


phyLatt = XCPeriTria(3,3)
Map = XCPeriTriaMapping(phyLatt)
auxLatt = Map.auxLatt

banlist = setdiff(_fullize(ineighbor(auxLatt)),_fullize(ineighbor(phyLatt)))
findpath(auxLatt,(2,[0,0]),[(4,[0,0]),],banlist)


# neighborsites_pbc(Map.auxLatt;banlist = banlist)
# setdiff(neighbor_pbc(Latt;level = 1, issort = false, ordered = false),banlist)
# banlist
# @load "Heisenberg/data/Latt_$(Lx)x$(Ly).jld2" Latt
# D = 2
# params = (J = 1.0, h = 0.0)
# @load "Heisenberg/data/ψ_$(Lx)x$(Ly)_$(D)_$(params).jld2" ψ


# H = let LocalSpace = TrivialSpinOneHalf,H = Hamiltonian()
#     addIntr2!(H, ineighbor(Latt), LocalSpace.SJ(params.J1 * diagm(ones(3))))
#     addIntr2!(H, ineighbor(Latt;level = 2), LocalSpace.SJ(params.J2 * diagm(ones(3))))
#     addIntr1!(H,1,LocalSpace.Sh(-[0,0,100]))
#     initialize!(Latt,H,ℂ^2)
# end

# H.nnnpath[((1, [0, 0]), (4, [0, 0]))]

```

---

## File: codes/lab/CTM.jl
```julia
using TensorKit,Random
include("../src/iPEPS.jl")

abstract type AbstractEnvironment end

mutable struct CTMEnvironment{L,Lx,Ly} <: AbstractEnvironment
    C::Matrix{AbstractTensorMap}
    T::Matrix{AbstractTensorMap}
    pspace::ElementarySpace
    function CTMEnvironment(Latt::AbstractLattice)
        return new{length(Latt),size(Latt)...}(Matrix{AbstractTensorMap}(undef,4, length(Latt)),Matrix{AbstractTensorMap}(undef,4, length(Latt)),ℂ^1)
    end
    CTMEnvironment(Map::LatticeMapping) = CTMEnvironment(Map.auxLatt)
end

# Base.getindex(env::CTMEnvironment, i::Int64, j::Int64) = env.C[i,j],env.T[i,j]


mutable struct CTMState{L,Lx,Ly} <: AbstractState
    M::Vector{AbstractTensorMap}
    nntable::Dict{Tuple,Tuple}
    nn2d::Dict{Tuple,AbstractDirection}
    pspace::ElementarySpace
    function CTMState(Latt::AbstractLattice)
        return new{length(Latt), size(Latt)...}(Vector{AbstractTensorMap}(),Dict{Tuple,Tuple}(),Dict{Tuple,AbstractDirection}(),ℂ^1)
    end
    CTMState(Map::LatticeMapping) = CTMState(Map.auxLatt)
    CTMState(ψ::LGState{L,Lx,Ly}) where {L,Lx,Ly} = new{L,Lx,Ly}(map(x -> λΓ2M(ψ[x]...),collect(1:L)), ψ.nntable, ψ.nn2d, ψ.pspace)
end

Base.length(::CTMState{L}) where L = L
Base.size(::CTMState{L, Lx, Ly}) where {L, Lx,Ly} = (Lx,Ly)
Base.getindex(ψ::CTMState, i::Int64) = ψ.M[i]

_d2(ψ::T, i::Int64, d1::AbstractDirection, d2::AbstractDirection) where T <: Union{LGState,CTMState} = ψ.nntable[(ψ.nntable[(i,[0,0]),d1][1],[0,0]),d2][1]
_d1(ψ::T, i::Int64, d::AbstractDirection) where T <: Union{LGState,CTMState} = ψ.nntable[(i,[0,0]),d][1]
_lu(ψ::T,i::Int64) where T <: Union{LGState,CTMState} = _d2(ψ,i,LEFT(),UP())
_ru(ψ::T,i::Int64) where T <: Union{LGState,CTMState} = _d2(ψ,i,RIGHT(),UP())
_ld(ψ::T,i::Int64) where T <: Union{LGState,CTMState} = _d2(ψ,i,LEFT(),DOWN())
_rd(ψ::T,i::Int64) where T <: Union{LGState,CTMState} = _d2(ψ,i,RIGHT(),DOWN())


# repeat for ru, ld, rd
function _build_Clu(Γlu::AbstractTensorMap, λr::AbstractTensorMap, λd::AbstractTensorMap)
    @tensor tmp[-1,-2,-3;-4,-5] ≔ Γlu[1,-2,-3,2,-5] * λr[-1,1] * λd[2,-4]
    return _build_Clu(tmp)
end
function _build_Cru(Γru::AbstractTensorMap, λd::AbstractTensorMap, λl::AbstractTensorMap)
    @tensor tmp[-1,-2,-3;-4,-5] ≔ Γru[-1,-2,-3,1,2] * λl[2,-5] * λd[1,-4]
    return _build_Cru(tmp)
end
function _build_Cld(Γld::AbstractTensorMap, λr::AbstractTensorMap, λu::AbstractTensorMap)
    @tensor tmp[-1,-2,-3;-4,-5] ≔ Γld[1,2,-3,-4,-5] * λr[-1,1] * λu[-2,2]
    return _build_Cld(tmp)
end
function _build_Crd(Γrd::AbstractTensorMap, λu::AbstractTensorMap, λl::AbstractTensorMap)
    @tensor tmp[-1,-2,-3;-4,-5] ≔ Γrd[-1,1,-3,-4,2] * λu[-2,1] * λl[2,-5]
    return _build_Crd(tmp)
end
function _build_Tr(Γr::AbstractTensorMap, λu::AbstractTensorMap, λd::AbstractTensorMap, λl::AbstractTensorMap)
    @tensor tmp[-1,-2,-3;-4,-5] ≔ Γr[-1,1,-3,2,3] * λu[-2,1] * λd[2,-4] * λl[3,-5]
    return _build_Tr(tmp)
end
function _build_Tu(Γu::AbstractTensorMap, λr::AbstractTensorMap, λd::AbstractTensorMap, λl::AbstractTensorMap)
    @tensor tmp[-1,-2,-3;-4,-5] ≔ Γu[1,-2,-3,2,3] * λr[-1,1] * λd[2,-4] * λl[3,-5]
    return _build_Tu(tmp)
end
function _build_Td(Γd::AbstractTensorMap, λr::AbstractTensorMap, λu::AbstractTensorMap, λl::AbstractTensorMap)
    @tensor tmp[-1,-2,-3;-4,-5] ≔ Γd[1,2,-3,-4,3] * λr[-1,1] * λu[-2,2] * λl[3,-5]
    return _build_Td(tmp)
end
function _build_Tl(Γl::AbstractTensorMap, λr::AbstractTensorMap, λu::AbstractTensorMap, λd::AbstractTensorMap)
    @tensor tmp[-1,-2,-3;-4,-5] ≔ Γl[1,2,-3,3,-5] * λr[-1,1] * λu[-2,2] * λd[3,-4]
    return _build_Tl(tmp)
end

_build_Clu(ψ::LGState,i::Int64) = _lu(ψ,i) |> x -> _build_Clu(ψ[x][1],ψ[x][2],ψ[x][4])
_build_Cru(ψ::LGState,i::Int64) = _ru(ψ,i) |> x -> _build_Cru(ψ[x][1],ψ[x][4],ψ[x][5])
_build_Cld(ψ::LGState,i::Int64) = _ld(ψ,i) |> x -> _build_Cld(ψ[x][1],ψ[x][2],ψ[x][3])
_build_Crd(ψ::LGState,i::Int64) = _rd(ψ,i) |> x -> _build_Crd(ψ[x][1],ψ[x][3],ψ[x][5])
_build_Tr(ψ::LGState,i::Int64) = _d1(ψ,i,RIGHT()) |> x -> _build_Tr(ψ[x][1],ψ[x][3],ψ[x][4],ψ[x][5])
_build_Tu(ψ::LGState,i::Int64) = _d1(ψ,i,UP()) |> x -> _build_Tu(ψ[x][1],ψ[x][2],ψ[x][4],ψ[x][5])
_build_Td(ψ::LGState,i::Int64) = _d1(ψ,i,DOWN()) |> x -> _build_Td(ψ[x][1],ψ[x][2],ψ[x][3],ψ[x][5])
_build_Tl(ψ::LGState,i::Int64) = _d1(ψ,i,LEFT()) |> x -> _build_Tl(ψ[x][1],ψ[x][2],ψ[x][3],ψ[x][4])

_build_Clu(ψ::CTMState,i::Int64) = _build_Clu(ψ[i])
_build_Cru(ψ::CTMState,i::Int64) = _build_Cru(ψ[i])
_build_Cld(ψ::CTMState,i::Int64) = _build_Cld(ψ[i])
_build_Crd(ψ::CTMState,i::Int64) = _build_Crd(ψ[i])
_build_Tr(ψ::CTMState,i::Int64) = _build_Tr(ψ[i])
_build_Tu(ψ::CTMState,i::Int64) = _build_Tu(ψ[i])
_build_Td(ψ::CTMState,i::Int64) = _build_Td(ψ[i])
_build_Tl(ψ::CTMState,i::Int64) = _build_Tl(ψ[i])



function _build_Clu(tmp::AbstractTensorMap)
    @tensor tmp′[-1,-2;-3,-4] ≔ tmp[-1,1,3,-3,2] * tmp'[-4,2,-2,1,3]
    # projl = isometry(domain(tmp′)',fuse(domain(tmp′)))
    sp = space(tmp′)
    projd = sp[3]' ⊗ sp[4]' |> x -> isometry(x,fuse(x))
    projr = sp[1] ⊗ sp[2] |> x -> isometry(fuse(x),x)
    return @tensor tmp′′[-1;-2] ≔ tmp′[1,2,3,4] * projr[-1,1,2] * projd[3,4,-2]
end

function _build_Cru(tmp::AbstractTensorMap)
    @tensor tmp′[-1,-2,-3,-4] ≔ tmp[1,2,3,-1,-3] * tmp'[-2,-4,1,2,3]
    tmp′ = permute(tmp′,(),(1,2,3,4))
    sp = space(tmp′)
    projd = sp[1]' ⊗ sp[2]' |> x -> isometry(x,fuse(x))
    projl = sp[3]' ⊗ sp[4]' |> x -> isometry(x,fuse(x))
    return permute((@tensor tmp′′[-1,-2] ≔ tmp′[1,2,3,4] * projl[3,4,-2] * projd[1,2,-1]),(),(1,2))
end


function _build_Cld(tmp::AbstractTensorMap)
    @tensor tmp′[-1,-2,-3,-4] ≔ tmp[-1,-3,3,1,2] * tmp'[1,2,-2,-4,3]
    sp = space(tmp′)
    projr = sp[1] ⊗ sp[2] |> x -> isometry(fuse(x),x)
    proju = sp[3] ⊗ sp[4] |> x -> isometry(fuse(x),x)
    return @tensor tmp′′[-1,-2] ≔ tmp′[1,2,3,4] * projr[-1,1,2] * proju[-2,3,4]
end

function _build_Crd(tmp::AbstractTensorMap)
    @tensor tmp′[-1,-2;-3,-4] ≔ tmp[1,-1,3,2,-3] * tmp'[2,-4,1,-2,3]
    sp = space(tmp′)
    proju = sp[1] ⊗ sp[2] |> x -> isometry(fuse(x),x)
    projl = sp[3]' ⊗ sp[4]' |> x -> isometry(x,fuse(x))
    return @tensor tmp′′[-1;-2] ≔ tmp′[1,2,3,4] * projl[3,4,-2] * proju[-1,1,2]
end

function _build_Tr(tmp::AbstractTensorMap)
    @tensor tmp′[-1,-2,-3;-4,-5,-6] ≔ tmp[1,-1,2,-5,-3] * tmp'[-6,-4,1,-2,2]
    sp = space(tmp′)
    proju = sp[1] ⊗ sp[2] |> x -> isometry(fuse(x),x)
    projd = sp[5]' ⊗ sp[6]' |> x -> isometry(x,fuse(x))
    # projl = sp[5]' ⊗ sp[6]' |> x -> isometry(x,fuse(x))
    # return @tensor tmp′′[-1;-2 -3] ≔ tmp′[1,2,3,4,5,6] * proju[-1,1,2] * projd[3,4,-2] * projl[5,6,-3]
    return @tensor tmp′′[-1 -2;-3 -4] ≔ tmp′[1,2,-3,-2,3,4] * proju[-1,1,2] * projd[3,4,-4]
end

function _build_Tu(tmp::AbstractTensorMap)
    @tensor tmp′[-1,-2,-3;-4,-5,-6] ≔ tmp[-1,1,2,-3,-5] * tmp'[-4,-6,-2,1,2]
    sp = space(tmp′)
    projr = sp[1] ⊗ sp[2] |> x -> isometry(fuse(x),x)
    # projd = sp[3]' ⊗ sp[4]' |> x -> isometry(x,fuse(x))
    projl = sp[5]' ⊗ sp[6]' |> x -> isometry(x,fuse(x))
    # return @tensor tmp′′[-1;-2 -3] ≔ tmp′[1,2,3,4,5,6] * projr[-1,1,2] * projd[3,4,-2] * projl[5,6,-3]
    return @tensor tmp′′[-1 -2;-3 -4] ≔ tmp′[1,2,-3,-2,5,6] * projr[-1,1,2] * projl[5,6,-4]
end

function _build_Td(tmp::AbstractTensorMap)
    @tensor tmp′[-1,-2,-3;-4,-5,-6] ≔ tmp[-1,-3,2,1,-5] * tmp'[1,-6,-2,-4,2]
    sp = space(tmp′)
    projr = sp[1] ⊗ sp[2] |> x -> isometry(fuse(x),x)
    # proju = sp[3] ⊗ sp[4] |> x -> isometry(fuse(x),x)
    projl = sp[5]' ⊗ sp[6]' |> x -> isometry(x,fuse(x))
    return @tensor tmp′′[-1 -2;-3 -4] ≔ tmp′[1,2,-2,-3,5,6] * projr[-1,1,2] * projl[5,6,-4]
end

function _build_Tl(tmp::AbstractTensorMap)
    @tensor tmp′[-1,-2,-3;-4,-5,-6] ≔ tmp[-1,-3,2,-5,1] * tmp'[-6,1,-2,-4,2]
    sp = space(tmp′)
    # projr = sp[1] ⊗ sp[2] |> x -> isometry(fuse(x),x)
    proju = sp[3] ⊗ sp[4] |> x -> isometry(fuse(x),x)
    projd = sp[5]' ⊗ sp[6]' |> x -> isometry(x,fuse(x))
    return @tensor tmp′′[-1 -2;-3 -4] ≔ tmp′[-2,-3,3,4,5,6] * proju[-1,3,4] * projd[5,6,-4]
end


function initialize!(env::CTMEnvironment{L},ψ::CTMState{L}) where L
    for i in 1:L
        env.C[1,i] = _build_Cru(ψ,i)
        env.C[2,i] = _build_Clu(ψ,i)
        env.C[3,i] = _build_Crd(ψ,i)
        env.C[4,i] = _build_Cld(ψ,i)

        env.T[1,i] = _build_Tr(ψ,i)
        env.T[2,i] = _build_Tu(ψ,i)
        env.T[3,i] = _build_Td(ψ,i)
        env.T[4,i] = _build_Tl(ψ,i)
    end
    env.pspace = ψ.pspace
    return env
end

_CTMRG!(env::CTMEnvironment{L},ψ::CTMState{L},algo::CTMRG,d::AbstractDirection) where L = map(1:L) do i; _CTMRG!(env,ψ,_d1(ψ,i,d),algo,d);end

# function _CTMRG!(env::CTMEnvironment{L},ψ::CTMState{L},i::Int64,j::Int64,algo::CTMRG{FastRG},::RIGHT) where L
#     Ml = ψ[i]
#     Mr = ψ[j]

# end

dataname = "Square/data/test"

Lx = 2
Ly = 2
Latt = PeriSqua(Lx,Ly)
D = 2
χ = 10
params = (J1 = 1.0, J2 = 0.0, h = 0.0)
@load "$(dataname)/Latt_$(Lx)x$(Ly).jld2" Latt
@load "$(dataname)/ψ_$(Lx)x$(Ly)_$(D)_$(params).jld2" ψ

env = CTMEnvironment(Latt)
ψ = CTMState(ψ)

@time initialize!(env,ψ)


algo = CTMRG(
    FastRG(),
    truncdim(D) & truncbelow(1e-12),
    truncdim(χ) & truncbelow(1e-12),
    1e-6,
    5
)


# env.T

# 检查C、T的空间是不是能对上


# _CTMRG!(env,ψ,algo,RIGHT())
# _CTMRG!(env,ψ,1,2,algo,RIGHT())
i = 1
j = 2

Ml = ψ[j]
Mr = ψ[j]

Cru = env.C[1,j]
Clu = env.C[2,j]
Crd = env.C[3,j]
Cld = env.C[4,j]

Tr = env.T[1,j]
Tu = env.T[2,j]
Td = env.T[3,j]
Tl = env.T[4,j]

function _Clu_svd(Clu::AbstractTensorMap, Tu::AbstractTensorMap, Tl::AbstractTensorMap, Ml::AbstractTensorMap,algo::CTMRG{FastRG})
    @tensor tmplu[-1,-2,-3,-4,-5,-6] ≔ Clu[2,1] * Tl[1,3,5,-6] * Tu[-1,6,4,2] * Ml[-2,4,7,-4,3] * Ml'[-5,5,-3,6,7]
    Uu,Clu′,Ul,ϵ = tsvd(tmplu,(1,2,3),(4,5,6);trunc = algo.χ_trunc)
    return Uu,Clu′,Ul,ϵ
end

# function _Cld_svd(Cld::AbstractTensorMap, Td::AbstractTensorMap, Tl::AbstractTensorMap, Ml::AbstractTensorMap,algo::CTMRG{FastRG})
#     @tensor tmpld[-1,-2,-3,-4,-5,-6] ≔ Cld[2,1] * Tl[-6,3,5,1] * Td[-1,4,6,2] * Ml[-2,-4,7,4,3] * Ml'[6,5,7,-3,-5]
#     Ud,Cld′,Ul,ϵ = tsvd(tmpld,(1,2,3),(4,5,6);trunc = algo.χ_trunc)
#     return Ud,permute(Cld′,(1,2),()),Ul,ϵ
# end
# function _Cru_svd(Cru::AbstractTensorMap, Tu::AbstractTensorMap, Tr::AbstractTensorMap, Mr::AbstractTensorMap,algo::CTMRG{FastRG})
#     @tensor tmpru[-1,-2,-3,-4,-5,-6] ≔ Cru[1,2] * Tu[2,6,4,-6] * Tr[1,5,3,-1] * Mr[3,4,7,-2,-4] * Mr'[-3,-5,5,6,7]
#     Ur,Cru′,Uu,ϵ = tsvd(tmpru,(1,2,3),(4,5,6);trunc = algo.χ_trunc)
#     return Ur,permute(Cru′,(),(1,2)),Uu,ϵ
# end

function _Cld_svd(Cld::AbstractTensorMap, Td::AbstractTensorMap, Tl::AbstractTensorMap, Ml::AbstractTensorMap,algo::CTMRG{FastRG},d::AbstractDirection)
    @tensor tmpld[-1,-2,-3,-4,-5,-6] ≔ Cld[2,1] * Tl[-6,3,5,1] * Td[-1,4,6,2] * Ml[-2,-4,7,4,3] * Ml'[6,5,7,-3,-5]
    if typeof(d) <: DOWN
        Ud,Cld′,Ul,ϵ = tsvd(tmpld,(1,2,3),(4,5,6);trunc = algo.χ_trunc)
        return Ud,permute(Cld′,(1,2),()),Ul,ϵ
    elseif typeof(d) <: LEFT
        Ul,Cld′,Ud,ϵ = tsvd(tmpld,(4,5,6),(1,2,3);trunc = algo.χ_trunc)
        return Ul,permute(Cld′,(1,2),()),Ud,ϵ
    else
        @error "direction not defined!"
    end
end

function _Cru_svd(Cru::AbstractTensorMap, Tu::AbstractTensorMap, Tr::AbstractTensorMap, Mr::AbstractTensorMap,algo::CTMRG{FastRG},d::AbstractDirection)
    @tensor tmpru[-1,-2,-3,-4,-5,-6] ≔ Cru[1,2] * Tu[2,6,4,-6] * Tr[1,5,3,-1] * Mr[3,4,7,-2,-4] * Mr'[-3,-5,5,6,7]
    if typeof(d) <: UP
        Ur,Cru′,Uu,ϵ = tsvd(tmpru,(1,2,3),(4,5,6);trunc = algo.χ_trunc)
        return Ur,permute(Cru′,(),(1,2)),Uu,ϵ
    elseif typeof(d) <: RIGHT
        Uu,Cru′,Ur,ϵ = tsvd(tmpru,(4,5,6),(1,2,3);trunc = algo.χ_trunc)
        return Uu,permute(Cru′,(),(1,2)),Ur,ϵ
    else
        @error "direction not defined!"
    end
end

function _Crd_svd(Crd::AbstractTensorMap, Td::AbstractTensorMap, Tr::AbstractTensorMap, Mr::AbstractTensorMap,algo::CTMRG{FastRG})
    @tensor tmprd[-1,-2,-3,-4,-5,-6] ≔ Crd[1,2] * Td[2,4,6,-6] * Tr[-1,5,3,1] * Mr[3,-2,7,4,-4] * Mr'[6,-5,5,-3,7]
    Ur,Crd′,Ud,ϵ = tsvd(tmprd,(1,2,3),(4,5,6);trunc = algo.χ_trunc)
    return Ur,Crd′,Ud,ϵ
end

function _Tl_proj(Tl::AbstractTensorMap,Uu::AbstractTensorMap,Ud::AbstractTensorMap,Ml::AbstractTensorMap)
    @tensor Tl′[-1,-2;-3,-4] ≔ Tl[1,2,4,7] * Uu[-1,3,5,1] * Ud[8,9,7,-4] * Ml[-2,3,6,8,2] * Ml'[9,4,-3,5,6]
end

function _Tr_proj(Tr::AbstractTensorMap,Uu::AbstractTensorMap,Ud::AbstractTensorMap,Mr::AbstractTensorMap)
    @tensor Tr′[-1,-2;-3,-4] ≔ Tr[1,4,2,7] * Uu[-1,1,3,5] * Ud[7,8,9,-4] * Mr[2,3,6,8,-3] * Mr'[9,-2,4,5,6]
end

function _Tu_proj(Tu::AbstractTensorMap,Ul::AbstractTensorMap,Ur::AbstractTensorMap,Mu::AbstractTensorMap)
    @tensor Tu′[-1,-2;-3,-4] ≔ Tu[1,4,2,7] * Ul[7,8,9,-4] * Ur[-1,3,5,1] * Mu[3,2,6,-3,8] * Mu'[-2,9,5,4,6]
end

function _Td_proj(Td::AbstractTensorMap,Ul::AbstractTensorMap,Ur::AbstractTensorMap,Md::AbstractTensorMap)
    @tensor Td′[-1,-2;-3,-4] ≔ Td[1,2,4,7] * Ul[7,8,9,-4] * Ur[-1,3,5,1] * Md[3,-2,6,2,8] * Md'[4,9,5,-3,6]
end

function _CTMRG!(env::CTMEnvironment{L},ψ::CTMState{L},j::Int64,algo::CTMRG{FastRG},::LEFT) where L
    Ml = ψ[j]
    # Cru = env.C[1,j]
    Clu = env.C[2,j]
    # Crd = env.C[3,j]
    Cld = env.C[4,j]

    # Tr = env.T[1,j]
    Tu = env.T[2,j]
    Td = env.T[3,j]
    Tl = env.T[4,j]

    _,Clu′,Ulu,ϵ = _Clu_svd(Clu,Tu,Tl,Ml,algo)
    Uld,Cld′,_,ϵ = _Cld_svd(Cld,Td,Tl,Ml,algo,LEFT())
    Tl′ = _Tl_proj(Tl,Ulu,Uld,Ml)

    env.C[2,j] = Clu′
    env.C[4,j] = Cld′
    env.T[4,j] = Tl′
end



function _CTMRG!(env::CTMEnvironment{L},ψ::CTMState{L},j::Int64,algo::CTMRG{FastRG},::RIGHT) where L
    Mr = ψ[j]
    Cru = env.C[1,j]
    # Clu = env.C[2,j]
    Crd = env.C[3,j]
    # Cld = env.C[4,j]

    Tr = env.T[1,j]
    Tu = env.T[2,j]
    Td = env.T[3,j]
    # Tl = env.T[4,j]

    _,Cru′,Uru,ϵ = _Cru_svd(Cru,Tu,Tr,Mr,algo,RIGHT())
    Urd,Crd′,_,ϵ = _Crd_svd(Crd,Td,Tr,Mr,algo)
    Tr′ = _Tr_proj(Tr,Uru,Urd,Mr)

    env.C[1,j] = Cru′
    env.C[3,j] = Crd′
    env.T[1,j] = Tr′
end



function _CTMRG!(env::CTMEnvironment{L},ψ::CTMState{L},j::Int64,algo::CTMRG{FastRG},::UP) where L
    Mu = ψ[j]
    Cru = env.C[1,j]
    Clu = env.C[2,j]
    # Crd = env.C[3,j]
    # Cld = env.C[4,j]

    Tr = env.T[1,j]
    Tu = env.T[2,j]
    # Td = env.T[3,j]
    Tl = env.T[4,j]

    Uul,Clu′,_,ϵ = _Clu_svd(Clu,Tu,Tl,Mu,algo)
    _,Cru′,Uur,ϵ = _Cru_svd(Cru,Tu,Tr,Mu,algo,UP())
    Tu′ = _Tu_proj(Tu,Uul,Uur,Mr)

    env.C[1,j] = Cru′
    env.C[2,j] = Clu′
    env.T[2,j] = Tu′
end



function _CTMRG!(env::CTMEnvironment{L},ψ::CTMState{L},j::Int64,algo::CTMRG{FastRG},::DOWN) where L
    Md = ψ[j]
    # Cru = env.C[1,j]
    # Clu = env.C[2,j]
    Crd = env.C[3,j]
    Cld = env.C[4,j]

    Tr = env.T[1,j]
    # Tu = env.T[2,j]
    Td = env.T[3,j]
    Tl = env.T[4,j]

    Udl,Cld′,_,ϵ = _Cld_svd(Cld,Td,Tl,Md,algo,DOWN())
    _,Crd′,Udr,ϵ = _Crd_svd(Crd,Td,Tr,Md,algo)
    Td′ = _Td_proj(Td,Udl,Udr,Mr)

    env.C[3,j] = Crd′
    env.C[4,j] = Cld′
    env.T[3,j] = Td′
end




# map([RIGHT(),UP(),LEFT(),DOWN()]) do d; _CTMRG!(env,ψ,algo,d); end

_CTMRG!(env,ψ,algo,UP())
# _CTMRG!(env,ψ,algo,RIGHT())
env.C
```

---

## File: codes/Kagome/main.jl
```julia
using TensorKit,Random
include("../src/iPEPS.jl")

Lx = 1
Ly = 1
Latt = PeriKagome(Lx,Ly)
@save "Kagome/data/Latt_$(Lx)x$(Ly).jld2" Latt
Map = PeriKagomeMapping(Latt)
params = (J1 = 1.0, h = 0.0)

H = let LocalSpace = TrivialSpinOneHalf,H = Hamiltonian()
    addIntr2!(H, ineighbor(Latt), LocalSpace.SJ(params.J1 * diagm(ones(3))))
    # addIntr2!(H, ineighbor(Latt;level = 3), LocalSpace.SJ(params.J3 * diagm(ones(3))))
    # addIntr1!(H, 1:length(Latt), - params.h * LocalSpace.Sh([0,0,1]))
    @time initialize!(Map,H,ℂ^2)
end

ψ = LGState(Map)
initialize!(Map,ψ,ℂ^2)

D = 10

sualgo = SimpleUpdate(
    DynamicSU(4),
    truncdim(D) & truncbelow(1e-12),
    1e-4,
    1000,
    [1,0.1,0.01,0.001,0.0001],
    0.0,
    0.0
)

SU!(ψ,H,sualgo)

# H = let LocalSpace = TrivialSpinOneHalf,H = Hamiltonian()
#     addIntr2!(H, ineighbor(Latt), LocalSpace.SJ(params.J1 * diagm(ones(3))))
#     addIntr2!(H, ineighbor(Latt;level = 3), LocalSpace.SJ(params.J3 * diagm(ones(3))))
#     initialize!(Map,H,ℂ^2)
# end

# sualgo.τs = [0.01,0.001]
# SU!(ψ,H,sualgo)


O = let obs = Observable(), LocalSpace = TrivialSpinOneHalf
    addObs1!(obs,1:length(Latt),LocalSpace.Sx)
    addObs1!(obs,1:length(Latt),LocalSpace.Sy)
    addObs1!(obs,1:length(Latt),LocalSpace.Sz)
    # addObs2!(obs,ineighbor(Latt),LocalSpace.SxSx)
    # addObs2!(obs,ineighbor(Latt),LocalSpace.SySy)
    # addObs2!(obs,ineighbor(Latt),LocalSpace.SzSz)
    initialize!(Latt,obs)
end

calObs!(O,ψ)
data = Dict(
    "Obs" => O.values,
    "E" => measure(ψ,H,sualgo),
)

@save "Kagome/data/data_$(Lx)x$(Ly)_$(D)_$(params).jld2" data
@save "Kagome/data/ψ_$(Lx)x$(Ly)_$(D)_$(params).jld2" ψ

data["E"]

```

---

## File: codes/Kagome/plot_pattern.jl
```julia
include("../src/iPEPS.jl")

Lx = 1
Ly = 1
@load "Kagome/data/Latt_$(Lx)x$(Ly).jld2" Latt

D = 10
params = (J1 = 1.0, h = 0.0)

@load "Kagome/data/data_$(Lx)x$(Ly)_$(D)_$(params).jld2" data
@load "Kagome/data/ψ_$(Lx)x$(Ly)_$(D)_$(params).jld2" ψ

Sx,Sy,Sz = map(x -> map(y -> data["Obs"][y][x], 1:length(Latt)),1:3)

figsize = (height = (Ly+1)*100, width = (Lx + 1)*100)

fig = Figure()
ax = Axis(fig[1,1];autolimitaspect = true,figsize...)

plotLatt!(ax,Latt;site = true,tplevel = (1,),sitelabel = false,
sitesize = 12*ones(length(Latt))
)

colors = get(colorschemes[:berlin],Sy,(-1/2,1/2))

for i in 1:length(Latt)
    arrowc!(ax,coordinate(Latt,i)...,1.5 *Sx[i],1.5 *Sy[i],linewidth = 3.0,color = colors[i])
end

Colorbar(fig[1,2],colormap = :bwr,colorrange = (-1/2,1/2),label = L"S_z")

resize_to_layout!(fig)
display(fig)

save("Kagome/figures/pattern_$(Lx)x$(Ly)_$(D)_$(params).png",fig)
save("Kagome/figures/pattern_$(Lx)x$(Ly)_$(D)_$(params).pdf",fig)

data["E"] / length(Latt)
hcat(Sx,Sy,Sz)
# ψ[4]

```

---

## File: codes/Square_U1/main.jl
```julia
using TensorKit,Random
include("../src/iPEPS.jl")

Lx = 4
Ly = 4
Latt = PeriSqua(Lx,Ly)
@save "Square_U1/data/Latt_$(Lx)x$(Ly).jld2" Latt
Map = PeriSquaMapping(Latt)
params = (J1 = 1.0, J2 = 0.75, h = 0.0)
LocalSpace = U₁Spin
H = let H = Hamiltonian()
    addIntr2!(H, ineighbor(Latt), params.J1 * LocalSpace.SS)
    addIntr2!(H, ineighbor(Latt;level = 2), params.J2 * LocalSpace.SS)
    # addIntr1!(H,1,- 100 * LocalSpace.Sz)
    initialize!(Map,H,LocalSpace.pspace)
end

ψ = LGState(Map)
initialize!(Map,ψ,LocalSpace.pspace,Rep[U₁](i => 1 for i in -5/2:1/2:5/2))

D = 4

sualgo = SimpleUpdate(
    truncdim(D) & truncbelow(1e-12),
    1e-4,
    1000,
    [0.1,0.01,0.001],
    0.0,
    0.0
)


SU!(ψ,H,sualgo)


O = let obs = Observable(), LocalSpace = U₁Spin
    addObs1!(obs,1:length(Latt),LocalSpace.Sz)
    addObs2!(obs,ineighbor(Latt),LocalSpace.SzSz)
    initialize!(Map,obs)
end

calObs!(O,ψ)
data = Dict(
    "Obs" => O.values,
    "E" => measure(ψ,H,sualgo.trunc),
)

@save "Square_U1/data/data_$(Lx)x$(Ly)_$(D)_$(params).jld2" data
@save "Square_U1/data/ψ_$(Lx)x$(Ly)_$(D)_$(params).jld2" ψ

@show data["E"]
data["Obs"]

```

---

## File: codes/Square_U1/plot_pattern.jl
```julia
include("../src/iPEPS.jl")

Lx = 4
Ly = 4
@load "Square_U1/data/Latt_$(Lx)x$(Ly).jld2" Latt

D = 4
params = (J1 = 1.0, J2 = 0.75, h = 0.0)

@load "Square_U1/data/data_$(Lx)x$(Ly)_$(D)_$(params).jld2" data

Sz = map(x -> map(y -> data["Obs"][y][x], 1:length(Latt)),[1,])[1]

figsize = (height = (Ly+1)*50, width = (Lx + 1)*50)

fig = Figure()
ax = Axis(fig[1,1];autolimitaspect = true,figsize...)

plotLatt!(ax,Latt;site = true,tplevel = (1,),sitelabel = false,
sitesize = 12*ones(length(Latt))
)

colors = get(colorschemes[:bwr],Sz,(-1/2,1/2))

for i in 1:length(Latt)
    arrowc!(ax,coordinate(Latt,i)...,0.0,1.5 *Sz[i],linewidth = 3.0,color = colors[i])
end

Colorbar(fig[1,2],colormap = :bwr,colorrange = (-1/2,1/2),label = L"S_z")

resize_to_layout!(fig)
display(fig)

save("Square_U1/figures/pattern_$(Lx)x$(Ly)_$(D)_$(params).png",fig)
save("Square_U1/figures/pattern_$(Lx)x$(Ly)_$(D)_$(params).pdf",fig)

data["E"]
# Sx

```

---

## File: codes/Honeycomb/main.jl
```julia
using TensorKit,Random
include("../src/iPEPS.jl")

Lx = 2
Ly = 2
Latt = ZZPeriHoneycomb(Lx,Ly)
@save "Honeycomb/data/Latt_$(Lx)x$(Ly).jld2" Latt
Map = ZZPeriHoneycombMapping(Latt)
params = (J1 = 0.0, J3 = 0.0, h = 0.0)

H = let LocalSpace = TrivialSpinOneHalf,H = Hamiltonian()
    addIntr2!(H, ineighbor(Latt), LocalSpace.SJ(params.J1 * diagm(ones(3))))
    addIntr2!(H, ineighbor(Latt;level = 3), LocalSpace.SJ(params.J3 * diagm(ones(3))))
    # addIntr1!(H, 1:length(Latt), - params.h * LocalSpace.Sh([0,0,1]))
    addIntr1!(H, 1, - 100 * LocalSpace.Sh([0,0,1]))
    @time initialize!(Map,H,ℂ^2)
end

ψ = LGState(Map)
initialize!(Map,ψ,ℂ^2)

D = 4

sualgo = SimpleUpdate(
    DynamicSU(3),
    truncdim(D) & truncbelow(1e-12),
    1e-4,
    1000,
    [1,0.1,0.01,0.001],
    0.0,
    0.0
)

SU!(ψ,H,sualgo)

# H = let LocalSpace = TrivialSpinOneHalf,H = Hamiltonian()
#     addIntr2!(H, ineighbor(Latt), LocalSpace.SJ(params.J1 * diagm(ones(3))))
#     addIntr2!(H, ineighbor(Latt;level = 3), LocalSpace.SJ(params.J3 * diagm(ones(3))))
#     initialize!(Map,H,ℂ^2)
# end

# sualgo.τs = [0.01,0.001]
# SU!(ψ,H,sualgo)


O = let obs = Observable(), LocalSpace = TrivialSpinOneHalf
    addObs1!(obs,1:length(Latt),LocalSpace.Sx)
    addObs1!(obs,1:length(Latt),LocalSpace.Sy)
    addObs1!(obs,1:length(Latt),LocalSpace.Sz)
    # addObs2!(obs,ineighbor(Latt),LocalSpace.SxSx)
    # addObs2!(obs,ineighbor(Latt),LocalSpace.SySy)
    # addObs2!(obs,ineighbor(Latt),LocalSpace.SzSz)
    initialize!(Latt,obs)
end

calObs!(O,ψ)
data = Dict(
    "Obs" => O.values,
    "E" => measure(ψ,H,sualgo),
)

@save "Honeycomb/data/data_$(Lx)x$(Ly)_$(D)_$(params).jld2" data
@save "Honeycomb/data/ψ_$(Lx)x$(Ly)_$(D)_$(params).jld2" ψ

data["E"]

```

---

## File: codes/Honeycomb/plot_pattern.jl
```julia
include("../src/iPEPS.jl")

Lx = 2
Ly = 2
@load "Honeycomb/data/Latt_$(Lx)x$(Ly).jld2" Latt

D = 4
params = (J1 = 0.0, J3 = 0.0, h = 0.0)

@load "Honeycomb/data/data_$(Lx)x$(Ly)_$(D)_$(params).jld2" data

Sx,Sy,Sz = map(x -> map(y -> data["Obs"][y][x], 1:length(Latt)),1:3)

figsize = (height = (Ly+1)*100, width = (Lx + 1)*100)

fig = Figure()
ax = Axis(fig[1,1];autolimitaspect = true,figsize...)

plotLatt!(ax,Latt;site = true,tplevel = (1,),sitelabel = false,
sitesize = 12*ones(length(Latt))
)

colors = get(colorschemes[:berlin],Sz,(-1/2,1/2))

for i in 1:length(Latt)
    arrowc!(ax,coordinate(Latt,i)...,1.5 *Sx[i],1.5 *Sz[i],linewidth = 3.0,color = colors[i])
end

Colorbar(fig[1,2],colormap = :bwr,colorrange = (-1/2,1/2),label = L"S_z")

resize_to_layout!(fig)
display(fig)

save("Honeycomb/figures/pattern_$(Lx)x$(Ly)_$(D)_$(params).png",fig)
save("Honeycomb/figures/pattern_$(Lx)x$(Ly)_$(D)_$(params).pdf",fig)

data["E"]
# Sx

```

---

## File: codes/lattice/XCPeriHoney.jl
```julia

include("../src/iPEPS.jl")


Lx = 1
Ly = 1

Latt = XCPeriHoneycomb(Lx,Ly)

# figsize = (height = (Ly+1)*80*sqrt(3)/3, width = (Lx + 1)*80)
figsize = getfigsize(Latt,40)
fig = Figure()
ax = Axis(fig[1,1];autolimitaspect = true,figsize...)

# latticescatter!(ax,Latt)
plotLatt!(ax,Latt;site = true,tplevel = (1,))
resize_to_layout!(fig)
display(fig)

save("lattice/figures/XCPeriHoney_$(Lx)x$(Ly).pdf",fig)
save("lattice/figures/XCPeriHoney_$(Lx)x$(Ly).png",fig)
# issorted.(neighbor(Latt))

neighbor_pbc(Latt)
```

---

## File: codes/lattice/PeriKagome.jl
```julia

include("../src/iPEPS.jl")
Lx = 2
Ly = 2
Latt = PeriKagome(Lx,Ly)

figsize = getfigsize(Latt,40)

fig = Figure()
ax = Axis(fig[1,1];autolimitaspect = true,figsize...)

# latticescatter!(ax,Latt)
plotLatt!(ax,Latt;site = true,tplevel = (1,))
resize_to_layout!(fig)
display(fig)

neighbor(Latt,1)

save("lattice/figures/PeriKagome_$(Lx)x$(Ly).pdf",fig)
save("lattice/figures/PeriKagome_$(Lx)x$(Ly).png",fig)
# ZZHCmap(Latt)
Map = PeriKagomeMapping(Latt)
# _Kagome_index(Latt)
# Latt[3]

findpath(Map.auxLatt,(3,[0,0]),(6,[0,0]),Map.banbonds)

```

---

## File: codes/lattice/PeriSqua.jl
```julia
using Random
include("../src/iPEPS.jl")

Lx = 4
Ly = 4

# Latt = PeriSqua(Lx,Ly,Tuple(shuffle(1:length(ψ))))
# Latt = PeriSqua(Lx,Ly,(1, 4, 5, 8, 2, 3, 6, 7, 9, 12, 13, 16, 10, 11, 14, 15))
Latt = PeriSqua(Lx,Ly)
figsize = (height = (Ly+1)*50, width = (Lx + 1)*50)

fig = Figure()
ax = Axis(fig[1,1];autolimitaspect = true,figsize...)

# latticescatter!(ax,Latt)
plotLatt!(ax,Latt;site = true,tplevel = (1,))

resize_to_layout!(fig)
display(fig)

neighbor(Latt,1)

save("lattice/figures/PeriSqua_$(Lx)x$(Ly).pdf",fig)
save("lattice/figures/PeriSqua_$(Lx)x$(Ly).png",fig)

# Latt.unitcell.lattice_vecs * neighbor_pbc(Latt)[10][2]
# neighbor_pbc(Latt)


# magLatt.lattice
# coors = map(x -> coordinate(magLatt,x), 1:length(magLatt))
# neighbor_pbc(Latt)

```

---

## File: codes/lattice/ZZPeriHoney.jl
```julia

include("../src/iPEPS.jl")

Lx = 2
Ly = 2
Latt = ZZPeriHoneycomb(Lx,Ly)
figsize = getfigsize(Latt)


fig = Figure()
ax = Axis(fig[1,1];autolimitaspect = true,figsize...)

# latticescatter!(ax,Latt)
plotLatt!(ax,Latt;site = true,tplevel = (1,))

resize_to_layout!(fig)
display(fig)

neighbor(Latt,1)

save("lattice/figures/ZZPeriHoneycomb_$(Lx)x$(Ly).pdf",fig)
save("lattice/figures/ZZPeriHoneycomb_$(Lx)x$(Ly).png",fig)



```

---

## File: codes/lattice/XCPeriTria.jl
```julia

include("../src/iPEPS.jl")


Lx = 3
Ly = 3

Latt = XCPeriTria(Lx,Ly)

figsize = (height = (Ly+1)*60*sqrt(3)/3, width = (Lx + 1)*60)

fig = Figure()
ax = Axis(fig[1,1];autolimitaspect = true,figsize...)

# latticescatter!(ax,Latt)
plotLatt!(ax,Latt;site = true,tplevel = (1,))

resize_to_layout!(fig)
display(fig)

neighbor(Latt,1)

save("lattice/figures/XCPeriTria_$(Lx)x$(Ly).pdf",fig)
save("lattice/figures/XCPeriTria_$(Lx)x$(Ly).png",fig)
# issorted.(neighbor(Latt))
# neighbor(Latt,1;issort = false)



```

---

## File: codes/backups/src/tools.jl
```julia


function stepτ(A::Float64)
    if A > 1e-3
        return 1e-1
    elseif 1e-3 ≥ A > 1e-5
        return 1e-2
    elseif 1e-5 ≥ A > 1e-7
        return 1e-3
    else
        return 1e-4
    end
end


function diagm(A::Pair{Int64, Vector{T}}) where T
    L = abs(A.first) + length(A.second)
    B = zeros(T,L,L)
    for i in 1:length(A.second)
        B[(A.first > 0 ? (i,abs(A.first) + i) : (abs(A.first) + i,i))...] = A.second[i]
    end
    return B
end
diagm(A::Vector) = diagm(0 => A)

Base.kron(A::AbstractTensorMap, B::AbstractTensorMap) = @tensor C[a, c; b, d] := A[a; b] * B[c; d]


```

---

## File: codes/backups/src/iPEPS.jl
```julia
using LatticeUtilities
using JLD2,TimerOutputs
using CairoMakie,LaTeXStrings,ColorSchemes


include("tools.jl")
include("lattice/abstract type.jl")
include("ProcessControl/type.jl")

include("Algorithm/SU.jl")
include("Algorithm/contract.jl")
include("Algorithm/tools.jl")

include("LocalSpace/spin.jl")
include("Observables/calObs.jl")
include("Operators/operations.jl")
include("Operators/hamiltonian.jl")
include("State/operations.jl")

include("lattice/simple lattice.jl")
include("lattice/composite lattice.jl")
include("lattice/tools.jl")
include("lattice/operations.jl")
include("lattice/plot.jl")
include("lattice/geometry.jl")
include("lattice/tree.jl")



```

---

## File: codes/backups/src/Operators/hamiltonian.jl
```julia
# O1_2_O2_l(A::AbstractTensorMap,pspace::ElementarySpace) = TensorMap(kron(convert(Array,A),diagm(ones(dim(pspace)))), pspace ⊗ pspace,pspace ⊗ pspace)
# O1_2_O2_r(A::AbstractTensorMap,pspace::ElementarySpace) = TensorMap(kron(diagm(ones(dim(pspace))),convert(Array,A)), pspace ⊗ pspace,pspace ⊗ pspace)
O1_2_O2_l(A::AbstractTensorMap,pspace::ElementarySpace) = kron(A,isometry(pspace,pspace))
O1_2_O2_r(A::AbstractTensorMap,pspace::ElementarySpace) = kron(isometry(pspace,pspace),A)

```

---

## File: codes/backups/src/Operators/operations.jl
```julia

function measure2(ψ::Dict,H::Dict)
    E = 0.0
    for ((i,j),v) in H["sites2"]
        E += _calObs2(ψ,H["H2"],Latt,i,j,v)
    end
    return E
end


```

---

## File: codes/backups/src/Observables/calObs.jl
```julia
function _calObs2(ψ::Dict, O::AbstractTensorMap,Latt::AbstractLattice, i::Int64, j::Int64, ::RIGHT)
    λlr, λlu, λld, λll= λs(ψ,Latt,i)
    λrr, λru, λrd, λrl= λs(ψ,Latt,j)
    Γl = ψ["Γ"][(Latt[i][2] + [1,1])...]
    Γr = ψ["Γ"][(Latt[j][2] + [1,1])...]
    @assert λlr == λrl

    Γl′ = λΓcontract(Γl, sqrt(λlr), λlu, λld, λll)
    Γr′ = λΓcontract(Γr, λrr, λru, λrd, sqrt(λrl))

    tmp = Γcontractlr(Γl′,Γr′)
    tmp′ = actionlr(tmp,O)

    return real(_inner(tmp′,tmp))
end

function _calObs2(ψ::Dict, O::AbstractTensorMap,Latt::AbstractLattice, i::Int64, j::Int64, ::UP)
    λur, λuu, λud, λul= λs(ψ,Latt,j)
    λdr, λdu, λdd, λdl= λs(ψ,Latt,i)
    Γu = ψ["Γ"][(Latt[j][2] + [1,1])...]
    Γd = ψ["Γ"][(Latt[i][2] + [1,1])...]
    @assert λud ≈ λdu

    Γu′ = λΓcontract(Γu, λur, λuu, sqrt(λud), λul)
    Γd′ = λΓcontract(Γd, λdr, sqrt(λdu), λdd, λdl)

    tmp = Γcontractud(Γd′, Γu′)
    tmp′ = actionud(tmp, O)

    return real(_inner(tmp′,tmp))
end


function _calObs2(ψ::Dict,O::AbstractTensorMap,Latt::AbstractLattice, i::Int64, j::Int64, v::Vector)
    R = Latt[j][2] - Latt[i][2] + v
    if R == [1,0]
        return _calObs2(ψ,O,Latt,i,j,RIGHT())
    elseif R == [0,1]
        return _calObs2(ψ,O,Latt,i,j,UP())
    end
end
```

---

## File: codes/backups/src/Algorithm/contract.jl
```julia


function invl(Γl′::AbstractTensorMap, λlu::AbstractTensorMap, λll::AbstractTensorMap, λld::AbstractTensorMap)
    iλlu, iλll, iλld = map(x -> inv(x),(λlu, λll, λld))
    @tensor Γl′[-1,-2,-3;-4,-5] = iλlu[-2,2] * iλll[5,-5] * iλld[4,-4] * Γl′[-1,2,-3,4,5]
    return Γl′
end

function invr(Γr′::AbstractTensorMap, λrr::AbstractTensorMap, λru::AbstractTensorMap, λrd::AbstractTensorMap)
    iλrr, iλru, iλrd = map(x -> inv(x),(λrr, λru, λrd))
    @tensor Γr′[-1,-2,-3;-4,-5] = iλrr[-1,1] * iλru[-2,2] * iλrd[4,-4] * Γr′[1,2,-3,4,-5]
    return Γr′
end

function invu(Γu′::AbstractTensorMap, λur::AbstractTensorMap, λuu::AbstractTensorMap, λul::AbstractTensorMap)
    iλur, iλuu, iλul = map(x -> inv(x),(λur, λuu, λul))
    @tensor Γu′[-1,-2,-3;-4,-5] = iλur[-1,1] * iλuu[-2,2] * iλul[5,-5] * Γu′[1,2,-3,-4,5]
    return Γu′
end
function invd(Γd′::AbstractTensorMap, λdr::AbstractTensorMap, λdd::AbstractTensorMap, λdl::AbstractTensorMap)
    iλdr, iλdd, iλdl = map(x -> inv(x),(λdr, λdd, λdl))
    @tensor Γd′[-1,-2,-3;-4,-5] = iλdr[-1,1] * iλdd[4,-4] * iλdl[5,-5] * Γd′[1,-2,-3,4,5]
    return Γd′
end

function Γcontractlr(Γl′::AbstractTensorMap, Γr′::AbstractTensorMap)
    @tensor tmp[-1,-2,-3,-4,-5;-6,-7,-8] ≔ Γl′[1,-3,-5,-7,-8] * Γr′[-1,-2,-4,-6,1]
    return tmp
end

function Γcontractud(Γd′::AbstractTensorMap,Γu′::AbstractTensorMap)
    @tensor tmp[-1,-2,-3,-4,-5;-6,-7,-8] ≔ Γu′[-2,-3,-5,1,-8] * Γd′[-1,1,-4,-6,-7]
    return tmp
end

function actionlr(tmp::AbstractTensorMap, O::AbstractTensorMap{T,S,2,2}) where {T,S}
    @tensor tmp′[-1,-2,-3,-4,-5;-6,-7,-8] ≔ tmp[-1,-2,-3,1,2,-6,-7,-8] * O[-5,-4,2,1]
    return tmp′
end

function actionlr(tmp::AbstractTensorMap, O::AbstractTensorMap{T,S,3,2}) where {T,S}
    @tensor tmp′[-1,-2,-3,-4,-5,-9;-6,-7,-8] ≔ tmp[-1,-2,-3,1,2,-6,-7,-8] * O[-5,-4,-9,2,1]
    return tmp′
end

function actionud(tmp::AbstractTensorMap, O::AbstractTensorMap{T,S,2,2}) where {T,S}
    @tensor tmp′[-1,-2,-3,-4,-5;-6,-7,-8] ≔ tmp[-1,-2,-3,1,2,-6,-7,-8] * O[-4,-5,1,2]
    return tmp′
end

function actionud(tmp::AbstractTensorMap, O::AbstractTensorMap{T,S,3,2}) where {T,S}
    @tensor tmp′[-1,-2,-3,-4,-5,-9;-6,-7,-8] ≔ tmp[-1,-2,-3,1,2,-6,-7,-8] * O[-4,-5,-9,1,2]
    return tmp′
end

function λΓcontract(Γ::AbstractTensorMap, 
    λlr::AbstractTensorMap, λlu::AbstractTensorMap, λld::AbstractTensorMap, λll::AbstractTensorMap)
    @tensor Γl′[-1,-2,-3;-4,-5] ≔ λlr[-1,1] * λlu[-2,2] * λll[5,-5] * λld[4,-4] * Γ[1,2,-3,4,5]
    return Γl′
end
```

---

## File: codes/backups/src/Algorithm/tools.jl
```julia

function pad(S::AbstractTensorMap, new_space::VectorSpace)
    # 1. 创建一个全零的新张量，定义在更大的空间上
    # S 通常是 (Space) -> (Space)
    S_padded = zeros(eltype(S), new_space, new_space)
    
    # 2. 遍历旧张量的 block，把数据拷过去
    # 注意：只有当 new_space 包含 old_space 的所有 sector 时才有效
    for (c, b) in blocks(S)
        # 获取新张量对应 sector 的 block 引用
        # 注意：这里假设 S_padded 也有 sector c
        # if hasblock(S_padded, c)
        b_padded = block(S_padded, c)
        
        # 拷贝数据 (假设维度是从左上角对齐)
        dims = size(b)
        b_padded[1:dims[1], 1:dims[2]] = b
        # end
    end
    
    return S_padded
end

function diff(A::AbstractTensorMap, B::AbstractTensorMap)
    if rank(A) == rank(B)
        return norm(A - B)
    elseif rank(A) > rank(B)
        return norm(A - pad(B,codomain(A)))
    else
        return norm(B - pad(A,codomain(B)))
    end
end

```

---

## File: codes/backups/src/Algorithm/SU.jl
```julia

function _SUupdate!(ψ::Dict, O::AbstractTensorMap,Latt::AbstractLattice, i::Int64, j::Int64, ::RIGHT, SUalgo::Dict)
    λlr, λlu, λld, λll= λs(ψ,Latt,i)
    λrr, λru, λrd, λrl= λs(ψ,Latt,j)
    Γl = ψ["Γ"][(Latt[i][2] + [1,1])...]
    Γr = ψ["Γ"][(Latt[j][2] + [1,1])...]
    @assert λlr == λrl

    Γl′ = λΓcontract(Γl, sqrt(λlr), λlu, λld, λll)
    Γr′ = λΓcontract(Γr, λrr, λru, λrd, sqrt(λrl))

    tmp′ = actionlr(Γcontractlr(Γl′,Γr′),O) |> x -> x + SUalgo["noise"] * rand(space(x))

    Γr′,Λ,Γl′,ϵ_trunc = tsvd(tmp′,(1,2,4,6),(3,5,7,8);trunc = truncbelow(SUalgo["ϵ"]) & truncdim(SUalgo["D"]))

    Γl′ = permute(Γl′,(1,2,3),(4,5))
    Γr′ = permute(Γr′,(1,2,3),(4,5))
    Λ = normalize(Λ)

    ϵ_λ = diff(ψ["λr"][(Latt[i][2] + [1,1])...], Λ)
    ψ["λr"][(Latt[i][2] + [1,1])...] = Λ


    ψ["Γ"][(Latt[i][2] + [1,1])...] = invl(Γl′,λlu, λll, λld)
    ψ["Γ"][(Latt[j][2] + [1,1])...] = invr(Γr′,λrr, λru, λrd)
    return ψ, ϵ_trunc, ϵ_λ
end

function _SUupdate!(ψ::Dict, O::AbstractTensorMap,Latt::AbstractLattice, i::Int64, j::Int64, ::UP, SUalgo::Dict)
    λur, λuu, λud, λul= λs(ψ,Latt,j)
    λdr, λdu, λdd, λdl= λs(ψ,Latt,i)
    Γu = ψ["Γ"][(Latt[j][2] + [1,1])...]
    Γd = ψ["Γ"][(Latt[i][2] + [1,1])...]
    @assert λud == λdu

    Γu′ = λΓcontract(Γu, λur, λuu, sqrt(λud), λul)
    Γd′ = λΓcontract(Γd, λdr, sqrt(λdu), λdd, λdl)

    tmp′ = actionud(Γcontractud(Γd′,Γu′), O) |> x -> x + SUalgo["noise"] * rand(space(x))

    Γu′,Λ,Γd′,ϵ_trunc = tsvd(tmp′,(2,3,5,8),(1,4,6,7);trunc = truncbelow(SUalgo["ϵ"]) & truncdim(SUalgo["D"]))
    Γu′ = permute(Γu′,(1,2,3),(5,4))
    Γd′ = permute(Γd′,(2,1,3),(4,5))
    Λ = normalize(Λ)
    ϵ_λ = diff(ψ["λu"][(Latt[i][2] + [1,1])...],Λ)

    ψ["λu"][(Latt[i][2] + [1,1])...] = Λ
    ψ["Γ"][(Latt[j][2] + [1,1])...] = invu(Γu′,λur, λuu, λul)
    ψ["Γ"][(Latt[i][2] + [1,1])...] = invd(Γd′,λdr, λdd, λdl)
    return ψ, ϵ_trunc, ϵ_λ
end


function _SUupdate!(ψ::Dict,H::Dict,Latt::AbstractLattice, SUalgo::Dict;pspace = ℂ^2)
    ϵ_trunc_tol = 0.0
    ϵ_λ_tol = 0.0
    for (ind,((i,j),v)) in enumerate(H["sites2"])
        R = Latt[j][2] - Latt[i][2] + v
        
        Heff = H["H2"]
        if i in H["sites1"]
            H1 = O1_2_O2_r(H["H1"],pspace) / H["sites1nb"][i]
            Heff += H1
        end

        if j in H["sites1"]
            H1 = O1_2_O2_l(H["H1"],pspace) / H["sites1nb"][j]
            Heff += H1
        end

        O = exp(- SUalgo["τ"] * Heff)
        if R == [1,0]
            _,ϵ_trunc,ϵ_λ = _SUupdate!(ψ,O,Latt,i,j,RIGHT(),SUalgo)
        elseif R == [0,1]
            _,ϵ_trunc,ϵ_λ = _SUupdate!(ψ,O,Latt,i,j,UP(),SUalgo)
        end
        ϵ_trunc_tol += ϵ_trunc
        ϵ_λ_tol += ϵ_λ
    end
    return ϵ_trunc_tol / 2length(ψ["Γ"]), ϵ_λ_tol / 2length(ψ["Γ"])
end

function SUupdate!(ψ::Dict,H::Dict,Latt::AbstractLattice, SUalgo::Dict)
    for τ in SUalgo["τs"]
        SUalgo["τ"] = τ
        for i in 1:SUalgo["N"]
            SUalgo["noise"] = 0.0
            ϵ,tol = _SUupdate!(ψ,H,Latt,SUalgo)
            tol < τ * SUalgo["tol"] && break
            if i == SUalgo["N"]
                println("SU update not converged!")
            end
        end
    end
end

```

---

## File: codes/backups/src/State/operations.jl
```julia
# _inner(tmp′::AbstractTensorMap{T,S,5,3},tmp::AbstractTensorMap{T,S,5,3}) where {T,S} = @tensor tmp′[1,2,3,4,5,6,7,8] * tmp'[6,7,8,1,2,3,4,5]
# _inner(tmp′::AbstractTensorMap{T,S,6,3},tmp::AbstractTensorMap{T,S,5,3}) where {T,S} = convert(Array,@tensor s[-1] ≔ tmp′[1,2,3,4,5,-1,6,7,8] * tmp'[6,7,8,1,2,3,4,5])
_inner(tmp′::AbstractTensorMap{T,S,3,1},tmp::AbstractTensorMap{T,S,3,1}) where {T,S} = @tensor tmp′[1,3,4,2] * tmp'[2,1,3,4]

# function _inner(Γ₁::AbstractTensorMap, O::AbstractTensorMap{T,S,2,1}, Γ₂::AbstractTensorMap) where {T,S}
#     return convert(Array,@tensor tmp[-1] ≔ Γ₁[1,2,3,5,6] * O[4,-1,3] * Γ₂'[5,6,1,2,4])
# end
function _inner(Γ₁::AbstractTensorMap, O::AbstractTensorMap{T,S,1,1}, Γ₂::AbstractTensorMap) where {T,S}
    return @tensor Γ₁[1,2,3,5,6] * O[4,3] * Γ₂'[5,6,1,2,4]
end
function λs(ψ::Dict,Latt::AbstractLattice,i::Int64)
    Lx,Ly = size(Latt)
    ind = Latt[i][2] + [1,1]
    indu = ind[1], mod(ind[2] - 1 + Ly - 1, Ly) + 1
    indl = mod(ind[1] - 1 + Lx - 1, Lx) + 1, ind[2]
    ψ["λr"][ind...], ψ["λu"][ind...], ψ["λu"][indu...], ψ["λr"][indl...]
end


function normalize!(Latt::AbstractLattice, ψ::Dict)
    for i in 1:length(Latt)
        ψ["λu"][i] /= norm(ψ["λu"][i])
        ψ["λr"][i] /= norm(ψ["λr"][i])
        ψ["Γ"][i] /= norm(ψ["Γ"][i])
    end
end

_swap_gate(pspace::ElementarySpace) = permute(id(pspace ⊗ pspace) , (2, 1), (3, 4))


```

---

## File: codes/backups/src/lattice/operations.jl
```julia
function neighbor(Latt::AbstractLattice;level::Int64 = 1,ordered::Bool = false,issort::Bool = true)
    return collect(map(x -> Tuple(issort ? sort(collect(Latt.sitemap[x])) : collect(Latt.sitemap[x])), eachcol(build_neighbor_table(Latt.bond[(ordered,level)], Latt.unitcell, Latt.lattice))))
end
function neighbor(Latt::AbstractLattice,i::Int64;level::Int64 = 1,ordered::Bool = false,issort::Bool = true)
    nb = neighbor(Latt;level = level,ordered = ordered,issort = issort)
    return neighbor(nb,i)
end
neighbor(nb::Vector,i::Int64) = filter(x -> i in x,nb)
neighbor_pbc(nb::Vector,i::Int64) = filter(x -> i in x[1],nb)

function neighborsites(Latt::AbstractLattice,i::Int64;level::Int64 = 1)
    return map(x -> x[1] == i ? x[2] : x[1], neighbor(Latt,i;level = level,ordered = false,issort = true))
end
"""
translation vector on lattice basis
"""
function displacement(Latt::AbstractLattice,i::Int64,j::Int64)
    return collect(sites_to_displacement(i,j,Latt.unitcell,Latt.lattice))
end
"""
translation vector in Descartes coordinate
"""
function distance(Latt::AbstractLattice,i::Int64,j::Int64)
    return collect(displacement_to_vec(displacement(Latt,Latt.asitemap[i],Latt.asitemap[j]),1,1,Latt.unitcell))
end
"""
position on lattice basis with sublattice index
"""
function location(Latt::AbstractLattice,i::Int64)
    return site_to_loc(Latt.asitemap[i],Latt.unitcell,Latt.lattice)
end
"""
position in Descartes coordinate
"""
function coordinate(Latt::AbstractLattice,i::Int64,v::Vector = [0,0])
    return loc_to_pos(Latt[i][2],Latt[i][1],Latt.unitcell) + Latt.unitcell.lattice_vecs * (size(Latt) .* v)
end
# """
#     coordinate(Latt::AbstractLattice, i::Int)

# 获取第 i 个格点的物理坐标 [x, y]。
# 索引顺序假设：基底索引(Basis) -> 宽度方向(W) -> 长度方向(L)
# """
# function coordinate(Latt::AbstractLattice, i::Int)
#     # 1. 获取基本参数
#     # Latt.lattice.L = [W, L]
#     W = Latt.lattice.L[1] 
    
#     a1 = Latt.unitcell.lattice_vecs[1]
#     a2 = Latt.unitcell.lattice_vecs[2]
#     basis_vecs = Latt.unitcell.basis_vecs
    
#     N_basis = length(basis_vecs) # 每个元胞内的格点数 (三角=1, 蜂窝=2)

#     # 2. 索引反解 (Linear Index -> n1, n2, basis_index)
#     # 变成 0-based 索引方便计算
#     idx_0 = i - 1
    
#     # 当前是第几个基底 (1-based)
#     b_idx = (idx_0 % N_basis) + 1
    
#     # 当前是第几个元胞 (0-based)
#     cell_idx = div(idx_0, N_basis)
    
#     # 解析元胞的 grid 坐标 (n1, n2)
#     n1 = cell_idx % W        # 对应 lattice.L[1] 方向
#     n2 = div(cell_idx, W)    # 对应 lattice.L[2] 方向

#     # 3. 计算矢量和
#     # R = n1*a1 + n2*a2 + r_basis
#     coord = n1 .* a1 .+ n2 .* a2 .+ basis_vecs[b_idx]
    
#     return coord
# end
"""
return tb = {L*W*N array}, satisfying tb[i,j,site1] -> site2 which can be obstain by a translation vector [i,j] from site1.
"""
function build_destination_array(Latt::AbstractLattice)
    W,L = Latt.lattice.L
    N = Latt.lattice.N
    tb = zeros(Int64,L,W,N)
    for s in 1:N, i in 1:L,j in 1:W
        tb[i,j,s] = site_to_site(s,[j,i],1,Latt.unitcell,Latt.lattice)
    end
    @assert 0 ∉ tb
    return tb
end
"""
return nbls = {level-th neighbor list}, maps = {array}, satisfying maps[i] = (bond connecting i, sites level-the neighboring i)
"""
function build_neighbor_array(Latt::AbstractLattice;level::Int64 = 1,ordered::Bool = false)
    maps = map_neighbor_table(build_neighbor_table(Latt.bond[(ordered,level)],Latt.unitcell,Latt.lattice))
    maps = [maps[i] for i in 1:Latt.lattice.N]
    nbls = neighbor(Latt;level = level,ordered = ordered)
    return nbls,maps
end
"""
return tb = {L*W*length(states) array}, satisfying tb[i,j,state1] -> state2 which can be obstain by a translation vector [i,j] from state1.
"""
function build_translation_array(Latt::AbstractLattice,states::Vector,intr::Int64=2)
    W,L = Latt.lattice.L
    N = Latt.lattice.N
    dntb = build_destination_array(Latt)
    tb = zeros(Int64,L,W,length(states))
    for i in 1:L, j in 1:W 
        perm = dntb[i,j,:]
        for (is,s) in enumerate(states)
            tb[i,j,is] = statepermute(s,perm,N,intr)
        end
    end
    return tb
end
"""
return tb = {Dict}, satisfying:
- tb[(i,)] -> vector which leads i again, i.e., the smallest periodicity; 
- tb[(i,j)] -> vector which leads j , i.e., the translation vector.
"""
function build_translation_vec_map(Latt::AbstractLattice,states::Vector,intr::Int64=2)
    W,L = Latt.lattice.L
    N = Latt.lattice.N
    dntb = build_destination_array(Latt)
    tb = Dict()
    for i in 1:L, j in 1:W
        perm = dntb[i,j,:]
        for s1 in states
            s2 = statepermute(s1,perm,N,intr)
            if s1 == s2
                exi = get(tb,(s1,),nothing)
                tb[(s1,)] = isnothing(exi) ? [i,j] : (sum(exi) < i+j ? exi : [i,j])
            else
                tb[Tuple(sort([s1,s2]))] = [i,j]
            end
        end
    end
    return tb
end

function _build_neighbor_table(bond::Bond{D}, unit_cell::UnitCell{D}, lattice::Lattice{D}) where {D}

    (; N) = lattice
    (; displacement, orbitals) = bond

    # initialize empty neighbor table
    neighbor_table = []

    # iterate over all unit cells
    for u in 1:N
        # get initial site
        s = loc_to_site(u, orbitals[1], unit_cell)
        # get final site
        s′,pbcv = _site_to_site(s, displacement, orbitals[2], unit_cell, lattice)
        # check if final site was found
        if s′ != 0
            # add to neighbor table
            push!(neighbor_table, ([s,s′],pbcv))
        end
    end

    # if isempty(neighbor_table)
    #     return zeros(Int, 2, 0)
    # else
    #     return hcat(neighbor_table...)
    # end
    return neighbor_table
end


function _site_to_site(s::Int, Δl, o::Int, unit_cell::UnitCell{D}, lattice::Lattice{D}) where {D}

    l = lattice.lvec

    # get unit cell location containing s₁
    o′ = site_to_loc!(l, s, unit_cell, lattice)

    # displace unit cell location
    @. l += Δl
    l₀ = deepcopy(l)

    # apply periodic boundary conditions
    pbc!(l, lattice)

    # get final site
    s′ = loc_to_site(l, o, unit_cell, lattice)

    return s′,collect(l₀ - l)
end

function _build_neighbor_table(bonds, unit_cell::UnitCell{D}, lattice::Lattice{D}) where {D}

    neighbor_tables = []
    for i in eachindex(bonds)
        neighbor_table = _build_neighbor_table(bonds[i], unit_cell, lattice)
        push!(neighbor_tables, neighbor_table...)
    end

    return neighbor_tables
end
"""
((i,j),v), v: i -> j lattice vector, real R = coord(j-i) + basis*v
"""
function neighbor_pbc(Latt::AbstractLattice;level::Int64 = 1,ordered::Bool = false, issort::Bool = false)
    nb = _build_neighbor_table(Latt.bond[(ordered,level)],Latt.unitcell,Latt.lattice)
    if issort
        nb =  map(x -> (Tuple(sort(collect(x[1]))),x[2]), nb)
    end
    return map(x -> (Tuple(Latt.sitemap[x[1]]),x[2]), nb)
end

function neighbor_pbc(Latt::AbstractLattice,i::Int64;level::Int64 = 1,ordered::Bool = false,issort::Bool = false)
    nb = neighbor_pbc(Latt;level = level,ordered = ordered,issort = issort)
    return neighbor_pbc(nb,i)
end

# function neighborsites_pbc(Latt::AbstractLattice,i::Int64;level::Int64 = 1)
#     return map(x -> (x[1][1] == i ? x[1][2] : x[1][1],x[2]), neighbor_pbc(Latt,i;level = level,ordered = false,issort = false))
# end
function neighborsites_pbc(Latt::AbstractLattice;level::Int64 = 1)
    nbsites = [[] for i in 1:length(Latt)]
    for ((i,j),v) in neighbor_pbc(Latt;level = level, issort = false, ordered = false)
        v = collect(Int.( v ./ size(Latt)))
        push!(nbsites[i], (j,v))
        push!(nbsites[j], (i,-v))
    end
    return nbsites
end

function ineighbor(Latt::AbstractLattice;level::Int64 = 1,ordered::Bool = false)
    nbs = Tuple[]
    for ((i,j),v) in neighbor_pbc(Latt;level = level, issort = false, ordered = ordered)
        v = collect(Int.( v ./ size(Latt)))
        push!(nbs,((i,[0,0]), (j,v)))
    end
    return nbs
end

```

---

## File: codes/backups/src/lattice/abstract type.jl
```julia
abstract type AbstractLattice end
# abstract type SimpleLattice{D,S,L} <: AbstractLattice end

Base.@propagate_inbounds Base.getindex(A::AbstractLattice, i::Int) = reverse(location(A,i))
Base.size(A::AbstractLattice) = A.lattice.L
TensorKit.dim(A::AbstractLattice) = dim(A.lattice)
TensorKit.dim(::Lattice{D}) where D = D
# Base.@propagate_inbounds Base.setindex!(A::SimpleLattice, value, i::Int) = 1




```

---

## File: codes/backups/src/lattice/geometry.jl
```julia

# example:
# - triangular
#     RBASIS3 = [(sqrt(3)/2,1/2,0.),(sqrt(3)/2,-1/2,0.),(0.,0.,1.)]
#     KBASIS2 = kbasis2(RBASIS3)
#     FBZpoint = [(1/6,1/3),(1/3,1/6),(1/6,-1/6),(-1/6,-1/3),(-1/3,-1/6),(-1/6,1/6)]
# - square
#     RBASIS3 = [(1.,0.,0.),(0.,1.,0.),(0.,0.,1.)]
#     KBASIS2 = kbasis2(RBASIS3)
#     FBZpoint = [(1/2,1/2),(1/2,-1/2),(-1/2,-1/2),(-1/2,1/2)]

coordinate(a::Union{Matrix,Vector};basis = KBASIS2) = basism(basis)*a

function kbasis3(basis::Vector)
    basis = collect.(basis)
    V = dot(basis[1],cross(basis[2],basis[3]))
    b1 = cross(basis[1],basis[2])*2*pi/V
    b2 = cross(basis[2],basis[3])*2*pi/V
    b3 = cross(basis[3],basis[1])*2*pi/V
    # return Tuple.([b1,b2,b3])
    return [b1,b2,b3]
end

function kbasis2(basis::Vector)
    kbasis = kbasis3(basis)
    kbasis2 = []
    for kvec in kbasis
        kvec[1] != kvec[2] && push!(kbasis2,kvec[1:2])
    end
    return kbasis2
end


function FBZboundary!(ax::Axis,BDpoint::Matrix;
    linewidth::Number = 2.0,
    color::Symbol = :black,
    showbasis::Bool = false,
    arrowsize::Number = 0.2,
    arrowwidth::Number = 2.0,
    arrowcolor::Symbol = :blue,kwargs...
    )
    BDpoint = hcat(BDpoint,BDpoint[:,1])
    boundary!(ax,BDpoint;linewidth = linewidth,color = color,kwargs...)
    if showbasis
        arrow0!(ax,0,0,KBASIS2[1]...;arrowsize = arrowsize,color = arrowcolor,linewidth = arrowwidth)
        arrow0!(ax,0,0,KBASIS2[2]...;arrowsize = arrowsize,color = arrowcolor,linewidth = arrowwidth)
    end

end

function boundary!(ax::Axis,BDpoint::Matrix;kwargs...)
    boundary!(ax,collect(eachcol(BDpoint));kwargs...) 
end

function boundary!(ax::Axis,BDpoint::Vector;basis = KBASIS2,
    shift = [0.,0.],
    linewidth::Number = 2.0,
    color::Symbol = :black,
    breathing = 1,kwargs...)
    coord = [basism(basis)*collect(vec) for vec in BDpoint]
    x = breathing*vcat([coord[ii][1] for ii in eachindex(coord)],coord[1][1]) .+ shift[1]
    y = breathing*vcat([coord[ii][2] for ii in eachindex(coord)],coord[1][2]) .+ shift[2]
    lines!(ax,x,y,linewidth = linewidth,color = color;kwargs...)
end

FBZboundary!(ax::Axis,BDpoint::Vector;kwargs...) = FBZboundary!(ax,hcat(collect.(BDpoint)...);kwargs...)


basism(basis::Vector) = hcat(collect.(basis)...)

function isinside(target::Vector,boundary::Matrix;isboundary::Bool = false,tol::Float64 = 1e-8)
    boundaryc = collect.(eachcol(boundary))
    map(x -> push!(x,0),boundaryc)
    targetc = vcat(target,0)
    judge = Vector{Bool}(undef,length(boundaryc))
    judge[end] = true
    std = cross(targetc .- boundaryc[end],boundaryc[1] .- boundaryc[end])[3]
    checkfunc(x,y) = isboundary ? >=(x,y) : >(x,y)
    for i in 1:length(boundaryc)-1
        judge[i] = checkfunc(cross(targetc .- boundaryc[i],boundaryc[i+1] .- boundaryc[i])[3] * std, -tol)
    end
    return sum(judge) == length(boundaryc)
end

isinside(target::Vector,boundary::Vector;basis = KBASIS2,kwargs...) = isinside(target,coordinate(hcat(collect.(boundary)...);basis = basis);kwargs...)
isinside(target::Tuple,boundary::Vector;basis = KBASIS2,kwargs...) = isinside(collect(target),boundary;kwargs...)


v2m(lsv::Vector) = hcat(collect.(lsv)...)

function vrange(lsv::Vector,N::Int64)
    Ls = [norm(lsv[i+1] .- lsv[i]) for i in 1:length(lsv)-1]
    Ns = Int.(round.(N*Ls/sum(Ls);digits=0))
    rnode = vcat(0,[sum(Ls[1:i]) for i in eachindex(Ls)])
    vpath = []
    rpath = []

    for (i,n) in enumerate(Ns)
        ts = range(0,1,n)
        push!(vpath,[lsv[i] + t*(lsv[i+1].-lsv[i]) for t in ts]...)
        push!(rpath,sum(Ls[1:i-1]) .+ ts*Ls[i]...)
    end
    return vpath,rpath,rnode
end
function orientate3(a::Vector,basis = [[0.,-1.],[-sqrt(3)/2,1/2],[sqrt(3)/2,1/2]])
    A = map(x -> dot(a,x),basis)
    return findfirst(x -> x == maximum(A),A),maximum(A)
end
```

---

## File: codes/backups/src/lattice/lattice.jl
```julia
using CairoMakie,LatticeUtilities

include("abstract type.jl")
# include("square.jl")
include("simple lattice.jl")
include("composite lattice.jl")
include("operations.jl")
include("plot.jl")
include("geometry.jl")
include("tools.jl")



```

---

## File: codes/backups/src/lattice/tools.jl
```julia
function generate_bonds(fwd_offsets, basis_idxs=(1,1))
    # basis_idxs: (from, to)
    # 如果 from != to (如 Honeycomb A->B)，则无须生成反向，全向=前向
    if basis_idxs[1] != basis_idxs[2]
        bonds = [Bond(basis_idxs, os) for os in fwd_offsets]
        return bonds, bonds
    else
        # 同一基底，需要生成反向以获得几何上的“所有邻居”
        all_offsets = vcat(fwd_offsets, [-1 .* os for os in fwd_offsets])
        fwd_bonds = [Bond(basis_idxs, os) for os in fwd_offsets]
        all_bonds = [Bond(basis_idxs, os) for os in all_offsets]
        return all_bonds, fwd_bonds
    end
end
# function Base.length(lat::SimpleLattice)
#     N_cells = prod(lat.lattice.L)             # W * L
#     N_basis = length(lat.unitcell.basis_vecs) # 基底数量 (Tri=1, Honey=2)
#     return N_cells * N_basis
# end

reverse_map(sitemap::Tuple) = Tuple([findfirst(x -> x == i,sitemap) for i in Tuple(1:length(sitemap))])

# function group(Latt::AbstractLattice, level0::Vector, level::Int64 = maximum(level0) + 1)
#     nbsites = vcat([neighbor(Latt,1;level = i) for i in level0]...)
#     initialsites = unique(vcat(collect.(nbsites)...))
#     groupsites = Vector[]
#     totalsites = Int64[]
#     to = TimerOutput()
#     for site in initialsites
#         site in totalsites && continue
#         l = 1
#         sublattsites = [site,]
#         while l ≤ length(sublattsites)
#             @timeit to "neighbor" nsites = neighborsites(Latt,sublattsites[l];level = level)
#             @timeit to "filter" push!(sublattsites, filter(x -> x ∉ sublattsites, nsites)...)
#             l += 1
#         end
#         @timeit to "sort" sort!(sublattsites)
#         push!(groupsites, sublattsites)
#         push!(totalsites, sublattsites...)
#     end
#     @assert isequal(1:length(Latt),sort(totalsites))
#     @assert length(groupsites) ≠ 1 "group failed, change the lattice size"
#     show(to)
#     return groupsites
# end

function group(Latt::AbstractLattice, level0::Vector, level::Int64 = maximum(level0) < 3 ? maximum(level0) + 1 : maximum(level0) + 2)
    nbsites = vcat([neighbor(Latt,1;level = i) for i in level0]...)
    initialsites = unique(vcat(collect.(nbsites)...))
    groupsites = Vector[]
    totalsites = Int64[]
    # to = TimerOutput()

    # @timeit to "neighbor" begin 
        nb = neighbor(Latt;level = level)
        nbsites = [Int64[] for _ in 1:length(Latt)]
        for (i,j) in nb 
            push!(nbsites[i],j)
            push!(nbsites[j],i)
        end
        nbsites = Tuple.(Tuple.(nbsites))
    # end
    
    for site in initialsites
        site in totalsites && continue
        l = 1
        sublattsites = [site,]
        while l ≤ length(sublattsites)
            # @timeit to "neighbor" nsites = neighborsites(Latt,sublattsites[l];level = level)
            # @timeit to "filter" 
            push!(sublattsites, filter(x -> x ∉ sublattsites, nbsites[sublattsites[l]])...)
            l += 1
        end
        # @timeit to "sort" 
        sort!(sublattsites)
        push!(groupsites, sublattsites)
        push!(totalsites, sublattsites...)
    end
    @assert isequal(1:length(Latt),sort(totalsites))
    @assert length(groupsites) ≠ 1 "group failed, change the lattice size"
    # show(to)
    return groupsites
end

function FCM(data::Matrix, centers::Matrix, m=2.0)
    n_samples = size(data, 2)
    n_clusters = size(centers, 2)
    weights = zeros(n_clusters, n_samples)
    
    for i in 1:n_samples
        x = data[:, i]
        dists = [norm(x - centers[:, c]) for c in 1:n_clusters]
        
        # FCM 隶属度公式
        for c in 1:n_clusters
            # 避免除以 0
            if dists[c] < 1e-10
                weights[:, i] .= 0.0
                weights[c, i] = 1.0
                break
            end
            
            sum_denom = sum((dists[c] / dists[j])^(2/(m-1)) for j in 1:n_clusters)
            weights[c, i] = 1.0 / sum_denom
        end
    end
    return weights
end

function _magnetic_cell_size(q_frac::Vector{Rational{Int}})
    # 1. 搜集所有满足相位条件的候选向量
    candidates = Vector{Int}[]
    search_range = 5:-1:-5 # 范围通常不需要太大，除非 Q 分母极大
    
    for u1 in search_range, u2 in search_range
        if u1 == 0 && u2 == 0; continue; end
        
        # 检查相位条件: Q . R = 2 * pi * integer
        # 即 h1*u1 + h2*u2 = integer
        phase = q_frac[1] * u1 + q_frac[2] * u2
        if isinteger(phase)
            push!(candidates, [u1, u2])
        end
    end
    
    # 2. 核心优化：先按向量长度排序
    # 这样我们在后面循环时，总是先尝试短向量
    sort!(candidates, by = v -> v[1]^2 + v[2]^2)
    
    min_vol = Inf
    min_len_sum = Inf
    best_vectors = ([], [])
    
    # 3. 寻找线性无关对
    for i in 1:length(candidates)
        for j in (i+1):length(candidates)
            v1 = candidates[i]
            v2 = candidates[j]
            
            # 计算体积 (行列式绝对值)
            vol = abs(v1[1]*v2[2] - v1[2]*v2[1])
            
            # 跳过共线向量 (vol=0)
            if vol == 0; continue; end
            
            # 计算两向量长度平方和，作为次级判据
            len_sum = (v1[1]^2 + v1[2]^2) + (v2[1]^2 + v2[2]^2)
            
            # 更新逻辑：
            # 1. 找到更小的体积 -> 必须更新
            # 2. 体积相同，但找到了更短的向量 -> 也要更新
            if vol < min_vol
                min_vol = vol
                min_len_sum = len_sum
                best_vectors = (v1, v2)
            elseif vol == min_vol && len_sum < min_len_sum
                min_len_sum = len_sum
                best_vectors = (v1, v2)
            end
        end
    end
    
    return Int(min_vol), best_vectors
end

kbasis2(Latt::AbstractLattice) = collect.(eachcol(Latt.unitcell.reciprocal_vecs))
# rbasis2(Latt::AbstractLattice) = collect.(eachcol(vcat(Latt.unitcell.lattice_vecs)))
# rbasis3(Latt::AbstractLattice) = collect.(eachcol(vcat(Latt.unitcell.lattice_vecs,zeros(2)')))
function hoppingvector(Latt::AbstractLattice,i::Int64,j::Int64,v::Vector)
    return coordinate(Latt,j) - coordinate(Latt,i) + Latt.unitcell.lattice_vecs * (size(Latt) .* v)
end

displacement(Latt::AbstractLattice,i::Tuple,j::Tuple) = coordinate(Latt,j...) - coordinate(Latt,j...)

```

---

## File: codes/backups/src/lattice/simple lattice.jl
```julia

mutable struct SimpleLattice{D,S,L} <: AbstractLattice
    unitcell::LatticeUtilities.UnitCell
    lattice::LatticeUtilities.Lattice
    bond::Dict
    sitemap::Tuple
    asitemap::Tuple
    group::Union{Nothing,Tuple}
    function SimpleLattice(unitcell::UnitCell,lattice::Lattice{D},bond::Dict,sitemap::Tuple = Tuple(1:*(lattice.L...))) where D
        @assert unitcell.n == 1
        S = lattice.L
        asitemap = reverse_map(sitemap)
        return new{D,S,*(S...)}(unitcell,lattice,bond,sitemap,asitemap,nothing)
    end
end

Base.length(::SimpleLattice{D,S,L}) where {D,S,L} = L

function PeriSqua(L::Int64, W::Int64, sitemap::Tuple = Tuple(1:L*W))
    # 定义正方晶格元胞
    sq = UnitCell(lattice_vecs = [[1., 0.], [0., 1.]], basis_vecs = [[0., 0.]])
    lattice = Lattice(L = [L, W], periodic = [true, true])

    # --- 定义前向偏移量 (Forward Offsets) ---
    
    # 1NN (d^2 = 1): (1,0), (0,1)
    os_1 = [[1, 0], [0, 1]]
    
    # 2NN (d^2 = 2): (1,1), (1,-1) [对角线]
    os_2 = [[1, 1], [1, -1]]
    
    # 3NN (d^2 = 4): (2,0), (0,2) [沿轴跳一步]
    os_3 = [[2, 0], [0, 2]]
    
    # 4NN (d^2 = 5): (2,1), (1,2), (2,-1), (1,-2) [马步]
    os_4 = [[2, 1], [1, 2], [2, -1], [1, -2]]
    
    # 5NN (d^2 = 8): (2,2), (2,-2) [对角跳一步]
    os_5 = [[2, 2], [2, -2]]
    
    # 6NN (d^2 = 9): (3,0), (0,3) [沿轴跳两步]
    os_6 = [[3, 0], [0, 3]]

    # --- 生成 Bond ---
    b1_all, b1_fwd = generate_bonds(os_1)
    b2_all, b2_fwd = generate_bonds(os_2)
    b3_all, b3_fwd = generate_bonds(os_3)
    b4_all, b4_fwd = generate_bonds(os_4)
    b5_all, b5_fwd = generate_bonds(os_5)
    b6_all, b6_fwd = generate_bonds(os_6)

    bond = Dict(
        # Order 1
        (true, 1) => b1_all, (false, 1) => b1_fwd,
        # Order 2
        (true, 2) => b2_all, (false, 2) => b2_fwd,
        # Order 3
        (true, 3) => b3_all, (false, 3) => b3_fwd,
        # Order 4
        (true, 4) => b4_all, (false, 4) => b4_fwd,
        # Order 5
        (true, 5) => b5_all, (false, 5) => b5_fwd,
        # Order 6
        (true, 6) => b6_all, (false, 6) => b6_fwd,
    )

    return SimpleLattice(sq, lattice, bond, sitemap)
end

function XCPeriTria(L::Int64, W::Int64, sitemap::Tuple = Tuple(1:L*W))
    tria = UnitCell(lattice_vecs = [[1., 0.], [0.5, sqrt(3)/2]], basis_vecs = [[0., 0.]])
    lattice = Lattice(L = [L, W], periodic = [true, true])

# --- 偏移量定义 ---
    
    # Order 1 (d^2=1): 6 neighbors
    os_1 = [[1, 0], [0, 1], [-1, 1]]
    
    # Order 2 (d^2=3): 6 neighbors
    os_2 = [[1, 1], [1, -2], [2, -1]]
    
    # Order 3 (d^2=4): 6 neighbors (2 * os_1)
    os_3 = [[2, 0], [0, 2], [-2, 2]]
    
    # Order 4 (d^2=7): 12 neighbors -> 6 forward offsets
    # 类似正方晶格的"马步"，但在三角晶格中方向更多
    os_4 = [[2, 1], [1, 2], [3, -1], [3, -2], [1, -3], [2, -3]]
    
    # Order 5 (d^2=9): 6 neighbors (3 * os_1)
    os_5 = [[3, 0], [0, 3], [-3, 3]]
    
    # Order 6 (d^2=12): 6 neighbors (2 * os_2)
    os_6 = [[2, 2], [2, -4], [4, -2]]

    # --- 生成 Bonds ---
    b1_all, b1_fwd = generate_bonds(os_1)
    b2_all, b2_fwd = generate_bonds(os_2)
    b3_all, b3_fwd = generate_bonds(os_3)
    b4_all, b4_fwd = generate_bonds(os_4)
    b5_all, b5_fwd = generate_bonds(os_5)
    b6_all, b6_fwd = generate_bonds(os_6)

    bond = Dict(
        (true, 1) => b1_all, (false, 1) => b1_fwd,
        (true, 2) => b2_all, (false, 2) => b2_fwd,
        (true, 3) => b3_all, (false, 3) => b3_fwd,
        (true, 4) => b4_all, (false, 4) => b4_fwd,
        (true, 5) => b5_all, (false, 5) => b5_fwd,
        (true, 6) => b6_all, (false, 6) => b6_fwd,
    )

    return SimpleLattice(tria, lattice, bond, sitemap)
end

```

---

## File: codes/backups/src/lattice/tree.jl
```julia
using AbstractTrees

abstract type AbstractTreeNode end
abstract type AbstractObservableTreeNode <: AbstractTreeNode end
# abstract type  <: AbstractTreeNode end

mutable struct LatticeTreeNode <: AbstractTreeNode
    A::Union{Nothing,Tuple}
    parent::Union{Nothing,LatticeTreeNode}
    children::Vector{LatticeTreeNode}

    function LatticeTreeNode(
        A::Union{Nothing,Tuple},
        parent::LatticeTreeNode,
        children::Vector{LatticeTreeNode}=LatticeTreeNode[],
    )
        return new(A,parent,children)
    end

    function LatticeTreeNode(
        A::Union{Nothing,Tuple},
        children::Vector{LatticeTreeNode}=LatticeTreeNode[],
    )
    return new(A,nothing,children)
    end

    # LatticeTreeNode() = LatticeTreeNode()
    # LatticeTreeNode(A::AbstractTensorMap) = LatticeTreeNode(IdentityOperator(A,0))
end

AbstractTrees.nodevalue(node::AbstractTreeNode) = node.A
AbstractTrees.parent(node::AbstractTreeNode) = node.parent
AbstractTrees.children(node::AbstractTreeNode) = node.children
AbstractTrees.ParentLinks(::Type{AbstractTreeNode}) = StoredParents()
AbstractTrees.ChildIndexing(::Type{AbstractTreeNode}) = IndexedChildren()
AbstractTrees.NodeType(::Type{AbstractTreeNode}) = HasNodeType()
AbstractTrees.nodetype(::T) where T <: AbstractTreeNode = T

function addchild!(node::AbstractTreeNode, child::AbstractTreeNode)
    isnothing(child.parent) ? child.parent = node : @assert child.parent == node
    push!(node.children, child)
    return nothing
end

function addchild!(node::T, A::Tuple) where T <: AbstractTreeNode
    addchild!(node,T(A))
    return nothing
end

function cutparent!(node::AbstractTreeNode)
    node.parent = nothing
    return node
end


function Base.show(io::IO, Root::AbstractTreeNode)
    print_tree(Root;maxdepth = 16)
    return nothing
end

isinside(A::Tuple{Int64, Vector{Int64}}, root::LatticeTreeNode) = A  ∈ map(x -> x.A,PreOrderDFS(root))

function findpath(Latt::AbstractLattice, initial::Tuple, target::Tuple, N::Int64 = 4)
    root = LatticeTreeNode(initial)
    buildtree!(root,neighborsites_pbc(Latt),initial,target,N)
    path = Vector[]
    for l in Leaves(root)
        if l.A == target
            tmppath = Tuple[]
            while !isnothing(l)
                push!(tmppath,l.A)
                l = l.parent
            end
            push!(path,tmppath)
        end
    end
    return Tuple.(path)
end

function buildtree!(root::LatticeTreeNode, nbsites::Vector, initial::Tuple, target::Tuple, N::Int64 = 4)
    totalsites = [initial,]

    leaves = collect(Leaves(root))
    while target ∉ map(x -> x.A, leaves)
        childrens = LatticeTreeNode[]
        childrensites = Tuple[]
        for l in leaves
            i,v = l.A
            for (inbs,nbs) in enumerate(map(x -> (x[1],x[2] + v),nbsites[i]))
                nbs in totalsites && continue 
                addchild!(l,nbs)
                push!(childrensites,nbs)
            end
            push!(childrens, l.children...)
        end
        push!(totalsites,childrensites...)
        leaves = childrens
    end
    return root
end


function findpath(Latt::AbstractLattice, initial::Tuple, targets::Vector, N::Int64 = 4)
    root = LatticeTreeNode(initial)
    leaves = collect(Leaves(root))
    totalsites = [initial,]
    nbsites = neighborsites_pbc(Latt)
    tgs = deepcopy(targets)
    while !isempty(tgs)
        childrens = LatticeTreeNode[]
        childrensites = Tuple[]
        for l in leaves
            i,v = l.A
            for (inbs,nbs) in enumerate(map(x -> (x[1],x[2] + v),nbsites[i]))
                nbs in totalsites && continue 
                addchild!(l,nbs)
                push!(childrensites,nbs)
            end
            push!(childrens, l.children...)
        end
        push!(totalsites,childrensites...)
        leaves = childrens
        setdiff!(tgs,map(x -> x.A,leaves))
    end
    paths = [Tuple[] for _ in eachindex(targets)]
    for l in PreOrderDFS(root)
        id = findfirst(x -> x == l.A, targets)
        isnothing(id) && continue
        tmppath = Tuple[]
        while !isnothing(l)
            push!(tmppath,l.A)
            l = l.parent
        end
        push!(paths[id], Tuple(tmppath))
    end

    return paths
end

```

---

## File: codes/backups/src/lattice/composite lattice.jl
```julia

mutable struct CompositeLattice{D,S,L} <: AbstractLattice
    unitcell::LatticeUtilities.UnitCell
    lattice::LatticeUtilities.Lattice
    bond::Dict
    sitemap::Tuple
    asitemap::Tuple
    group::Union{Nothing,Tuple}
    function CompositeLattice(unitcell::UnitCell,lattice::Lattice{D},bond::Dict,sitemap::Tuple = Tuple(1:*(lattice.L...) * unitcell.n)) where D
        asitemap = Tuple([findfirst(x -> x == i,sitemap) for i in Tuple(1:*(lattice.L...) * unitcell.n)])
        return new{D,lattice.L,*(lattice.L...) * unitcell.n}(unitcell,lattice,bond,sitemap,asitemap,nothing)
    end
end

Base.length(::CompositeLattice{D,S,L}) where {D,S,L} = L

function XCPeriHoneycomb(L::Int64, W::Int64, sitemap::Tuple = Tuple(1:2L*W))
honey = UnitCell(
        lattice_vecs = [[1., 0.], [0.5, sqrt(3)/2]],
        basis_vecs   = [[0., 0.], [0.5, sqrt(3)/6]] 
    )
    lattice = Lattice(L = [L, W], periodic = [true, true])

    # --- 辅助变量 ---
    # 三角晶格前向 (用于同子格 A-A 连接)
    tri_fwd_1 = [[1, 0], [0, 1], [-1, 1]]           # d^2=1
    tri_fwd_2 = [[1, 1], [1, -2], [2, -1]]          # d^2=3

    # --- 偏移量定义 ---

    # Order 1 (A->B, d^2=1/3): 3 neighbors
    os_1 = [[0, 0], [-1, 0], [0, -1]]

    # Order 2 (A->A / B->B, d^2=1): 6 neighbors
    # 使用 tri_fwd_1

    # Order 3 (A->B, d^2=4/3): 3 neighbors
    os_3 = [[1, -1], [-1, 1], [-1, -1]]

    # Order 4 (A->B, d^2=7/3): 6 neighbors
    os_4 = [[1, 0], [0, 1], [-2, 1], [-1, 2], [1, -2], [2, -1]]

    # Order 5 (A->A / B->B, d^2=3): 6 neighbors
    # 使用 tri_fwd_2

    # Order 6 (A->B, d^2=13/3): 3 neighbors
    # 几何上对应 3NN 的更远延伸
    os_6 = [[2, -2], [-2, 2], [-2, -2]]

    # --- 生成 Bonds ---
    
    # A->B 类型 (Order 1, 3, 4, 6)
    b1_all, _ = generate_bonds(os_1, (1, 2))
    b3_all, _ = generate_bonds(os_3, (1, 2))
    b4_all, _ = generate_bonds(os_4, (1, 2))
    b6_all, _ = generate_bonds(os_6, (1, 2))

    # A->A / B->B 类型 (Order 2, 5)
    # 2NN
    b2a_all, b2a_fwd = generate_bonds(tri_fwd_1, (1, 1))
    b2b_all, b2b_fwd = generate_bonds(tri_fwd_1, (2, 2))
    b2_all = vcat(b2a_all, b2b_all)
    b2_fwd = vcat(b2a_fwd, b2b_fwd)
    
    # 5NN
    b5a_all, b5a_fwd = generate_bonds(tri_fwd_2, (1, 1))
    b5b_all, b5b_fwd = generate_bonds(tri_fwd_2, (2, 2))
    b5_all = vcat(b5a_all, b5b_all)
    b5_fwd = vcat(b5a_fwd, b5b_fwd)

    bond = Dict(
        # Order 1 (AB)
        (true, 1) => b1_all, (false, 1) => b1_all,
        # Order 2 (AA/BB)
        (true, 2) => b2_all, (false, 2) => b2_fwd,
        # Order 3 (AB)
        (true, 3) => b3_all, (false, 3) => b3_all,
        # Order 4 (AB)
        (true, 4) => b4_all, (false, 4) => b4_all,
        # Order 5 (AA/BB)
        (true, 5) => b5_all, (false, 5) => b5_fwd,
        # Order 6 (AB)
        (true, 6) => b6_all, (false, 6) => b6_all,
    )
    
    return CompositeLattice(honey, lattice, bond, sitemap)
end
```

---

## File: codes/backups/src/lattice/plot.jl
```julia

function plotLatt!(ax::Axis,Latt::AbstractLattice,
    # xshift::Vector = collect.(eachcol(Latt.unitcell.lattice_vecs))[1],
    # yshift::Vector = collect.(eachcol(Latt.unitcell.lattice_vecs))[2],
    ;kwargs...)

    Lx,Ly = size(Latt)

    bond = get(kwargs, :bond, true)
    tplevel = get(kwargs, :tplevel, (1))
    site = get(kwargs, :site, false)
    selectedsite = get(kwargs,:selectedsite,1:length(Latt))
    sitelabel = get(kwargs, :sitelabel, true)
    sitesize = get(kwargs, :sitesize, 16 .* ones(length(selectedsite)))
    sitecolor = get(kwargs, :sitecolor, [:grey for _ in 1:length(selectedsite)])
    sitealpha = get(kwargs, :sitealpha, ones(length(selectedsite)))
    total_shift = get(kwargs, :total_shift, [0,0])
    
    linewidth = get(kwargs, :linewidth, 2)
    linecolor = get(kwargs, :linecolor, RGBf(0.5, 0.5, 0.5))


    if bond
        for level in tplevel
            # NN bond 
            for ((i, j),v) in get(kwargs,:pairs,neighbor_pbc(Latt;level = level,issort = false))

                    x = map([i, j]) do i
                        coordinate(Latt, i)[1] + total_shift[1]
                    end
                    y = map([i, j]) do i
                        coordinate(Latt, i)[2] + total_shift[2]
                    end

                    x[2] += (Latt.unitcell.lattice_vecs * v)[1]
                    y[2] += (Latt.unitcell.lattice_vecs * v)[2]
                    # x[1] -= v[1] * xshift[1] + v[1] * yshift[1]
                    # y[1] -= v[1] * xshift[2] + v[2] * yshift[2]

                    # if abs((coordinate(Latt,i) .- coordinate(Latt,j))[1]) > (Lx-1)*xshift[1] - 1e-5 
                    #     x[findmin(x)[2]] += xshift[1] * Lx
                    #     y[findmin(y)[2]] += xshift[2] * Lx
                    # end

                    # if abs((coordinate(Latt,i) .- coordinate(Latt,j))[2]) > (Ly-1)*yshift[2] - 1e-5 
                    #     x[findmin(x)[2]] += yshift[1] * Ly
                    #     y[findmin(y)[2]] += yshift[2] * Ly
                    # end

                    lines!(ax, x, y;
                        linewidth=linewidth,
                        color=linecolor,
                    )
            end
        end
    end

    if site
        for (i,s) in enumerate(selectedsite)
                x, y = coordinate(Latt, s)

                CairoMakie.scatter!(ax, x + total_shift[1], y + total_shift[2];
                    markersize=sitesize[i],
                    color=sitecolor[i],
                    alpha = sitealpha[i])
        
                sitelabel && text!(ax, x + 0.05 + total_shift[1], y + 0.05 + total_shift[2]; text = "$s")
        end
    end
    
end


function arrow0!(ax::Axis,x, y, u, v; arrowsize=0.386, color=:black, transparency=1,linewidth = 1.2)
    nuv = sqrt(u^2 + v^2)
    v1, v2 = [u;v] / nuv,  [-v;u] / nuv
    v4 = (3*v1 + v2)/3.1623  # sqrt(10) to get unit vector
    v5 = v4 - 2*(v4'*v2)*v2
    v4, v5 = arrowsize*nuv*v4, arrowsize*nuv*v5
    lines!(ax,[x,x+u], [y,y+v], color=(color,transparency),linewidth = linewidth)
    lines!(ax,[x+u,x+u-v5[1]], [y+v,y+v-v5[2]], color=(color,transparency),linewidth = linewidth)
    lines!(ax,[x+u,x+u-v4[1]], [y+v,y+v-v4[2]], color=(color,transparency),linewidth = linewidth)
end

function arrowc!(ax::Axis,x, y, u, v; kwargs...)
    arrow0!(ax,x-u/2,y-v/2,u,v;kwargs...)
end

function arrow2!(ax::Axis,x, y, u, v; arrowsize=0.386, color=:black, transparency=1,linewidth = 1.2)
    nuv = sqrt(u^2 + v^2)
    v1, v2 = [u;v] / nuv,  [-v;u] / nuv
    v4 = (3*v1 + v2)/3.1623  # sqrt(10) to get unit vector
    v5 = v4 - 2*(v4'*v2)*v2
    v4, v5 = arrowsize*nuv*v4, arrowsize*nuv*v5
    lines!(ax,[x,x+u], [y,y+v], color=(color,transparency),linewidth = linewidth)
    lines!(ax,[x+u,x+u-v5[1]], [y+v,y+v-v5[2]], color=(color,transparency),linewidth = linewidth)
    lines!(ax,[x+u,x+u-v4[1]], [y+v,y+v-v4[2]], color=(color,transparency),linewidth = linewidth)
end

function arrowz!(ax::Axis3,x,y,z, s; arrowsize=0.386, color=:black, transparency=1,linewidth = 1.2)
    u=0
    v=s
    nuv = sqrt(u^2 + v^2)
    v1, v2 = [u;v] / nuv,  [-v;u] / nuv
    v4 = (3*v1 + v2)/3.1623  # sqrt(10) to get unit vector
    v5 = v4 - 2*(v4'*v2)*v2
    v4, v5 = arrowsize*nuv*v4, arrowsize*nuv*v5
    lines!(ax,[x,x],[y,y+u], [z,z+v], color=(color,transparency),linewidth = linewidth)
    lines!(ax,[x,x],[y+u,y+u-v5[1]], [z+v,z+v-v5[2]], color=(color,transparency),linewidth = linewidth)
    lines!(ax,[x,x],[y+u,y+u-v4[1]], [z+v,z+v-v4[2]], color=(color,transparency),linewidth = linewidth)
end


```

---

## File: codes/backups/src/ProcessControl/type.jl
```julia
abstract type AbstractDirection end

struct RIGHT <: AbstractDirection end
struct UP <: AbstractDirection end
struct LEFT <: AbstractDirection end
struct DOWN <: AbstractDirection end

Base.adjoint(::RIGHT) = LEFT()
Base.adjoint(::LEFT) = RIGHT()
Base.adjoint(::UP) = DOWN()
Base.adjoint(::DOWN) = UP()


```

---

## File: codes/backups/src/LocalSpace/spin.jl
```julia

module TrivialSpinOneHalf

using TensorKit

const pspace = ℂ^2

Sxm = [0 1;1 0] / 2
Sym = [0 -1im;1im 0] / 2
Szm = [1 0;0 -1] / 2

const Sx = TensorMap(Sxm, pspace, pspace)
const Sy = TensorMap(Sym, pspace, pspace)
const Sz = TensorMap(Szm, pspace, pspace)

const SxSx = TensorMap(kron(Sxm,Sxm),pspace ⊗ pspace, pspace ⊗ pspace)
const SySy = TensorMap(kron(Sym,Sym),pspace ⊗ pspace, pspace ⊗ pspace)
const SzSz = TensorMap(kron(Szm,Szm),pspace ⊗ pspace, pspace ⊗ pspace)

const SxSy = TensorMap(kron(Sxm,Sym),pspace ⊗ pspace, pspace ⊗ pspace)
const SySx = TensorMap(kron(Sym,Sxm),pspace ⊗ pspace, pspace ⊗ pspace)

const SxSz = TensorMap(kron(Sxm,Szm),pspace ⊗ pspace, pspace ⊗ pspace)
const SzSx = TensorMap(kron(Szm,Sxm),pspace ⊗ pspace, pspace ⊗ pspace)

const SySz = TensorMap(kron(Sym,Szm),pspace ⊗ pspace, pspace ⊗ pspace)
const SzSy = TensorMap(kron(Szm,Sym),pspace ⊗ pspace, pspace ⊗ pspace)

const SS = SxSx + SySy + SzSz

const Sv = TensorMap(cat(map(x -> reshape(x,2,1,2),(Sxm,Sym,Szm))...;dims = 2), pspace ⊗ ℂ^3, pspace)
const Sh(h::Vector) = h[1] * Sx + h[2] * Sy + h[3] * Sz

const SJ(J::Matrix) = let 
    SSM = [
     SxSx SxSy SxSz;
     SySx SySy SySz;
     SzSx SzSy SzSz
    ]
     return sum(SSM .* J)
end

end

# densify([TrivialSpinOneHalf.Sx,TrivialSpinOneHalf.Sy,TrivialSpinOneHalf.Sz]) == TrivialSpinOneHalf.Sv


```

---

## File: codes/Square_SU2/main.jl
```julia
using TensorKit,Random
include("../src/iPEPS.jl")

Lx = 4
Ly = 4
Latt = PeriSqua(Lx,Ly)
@save "Square_SU2/data/Latt_$(Lx)x$(Ly).jld2" Latt
Map = PeriSquaMapping(Latt)
params = (J1 = 1.0, J2 = 0.7, h = 0.0)
LocalSpace = SU₂Spin
H = let H = Hamiltonian()
    addIntr2!(H, ineighbor(Latt), params.J1 * LocalSpace.SS)
    addIntr2!(H, ineighbor(Latt;level = 2), params.J2 * LocalSpace.SS)
    # addIntr1!(H,1,LocalSpace.Sh(-[0,0,10000]))
    initialize!(Map,H,LocalSpace.pspace)
end

ψ = LGState(Map)
initialize!(Map,ψ,LocalSpace.pspace,Rep[SU₂](i => 1 for i in 0:1//2:3))

D = 6

sualgo = SimpleUpdate(
    truncdim(D) & truncbelow(1e-12),
    1e-4,
    1000,
    [0.1,],
    0.0,
    0.0
)

# ψ[1][1]

SU!(ψ,H,sualgo)

# H = let LocalSpace = TrivialSpinOneHalf,H = Hamiltonian()
#     addIntr2!(H, ineighbor(Latt), LocalSpace.SJ(params.J1 * diagm(ones(3))))
#     addIntr2!(H, ineighbor(Latt;level = 2), LocalSpace.SJ(params.J2 * diagm(ones(3))))
#     initialize!(Map,H,ℂ^2)
# end

# sualgo.τs = [0.01,0.001]
# SU!(ψ,H,sualgo)


O = let obs = Observable()
    addObs2!(obs,ineighbor(Latt),LocalSpace.SS)
    initialize!(Map,obs)
end

calObs!(O,ψ)
data = Dict(
    "Obs" => O.values,
    "E" => measure(ψ,H,sualgo.trunc),
)

@save "Square_SU2/data/data_$(Lx)x$(Ly)_$(D)_$(params).jld2" data
@save "Square_SU2/data/ψ_$(Lx)x$(Ly)_$(D)_$(params).jld2" ψ

@show data["E"]
data["Obs"]

```

---

## File: codes/Square_SU2/plot_pattern.jl
```julia
include("../src/iPEPS.jl")

Lx = 4
Ly = 4
@load "Square_U1/data/Latt_$(Lx)x$(Ly).jld2" Latt

D = 3
params = (J1 = 1.0, J2 = 0.7, h = 0.0)

@load "Square_U1/data/data_$(Lx)x$(Ly)_$(D)_$(params).jld2" data

Sz = map(x -> map(y -> data["Obs"][y][x], 1:length(Latt)),[1,])[1]

figsize = (height = (Ly+1)*50, width = (Lx + 1)*50)

fig = Figure()
ax = Axis(fig[1,1];autolimitaspect = true,figsize...)

plotLatt!(ax,Latt;site = true,tplevel = (1,),sitelabel = false,
sitesize = 12*ones(length(Latt))
)

colors = get(colorschemes[:bwr],Sz,(-1/2,1/2))

for i in 1:length(Latt)
    arrowc!(ax,coordinate(Latt,i)...,1.5 *Sx[i],1.5 *Sz[i],linewidth = 3.0,color = colors[i])
end

Colorbar(fig[1,2],colormap = :bwr,colorrange = (-1/2,1/2),label = L"S_z")

resize_to_layout!(fig)
display(fig)

save("Square_U1/figures/pattern_$(Lx)x$(Ly)_$(D)_$(params).png",fig)
save("Square_U1/figures/pattern_$(Lx)x$(Ly)_$(D)_$(params).pdf",fig)

data["E"]
# Sx

```

---

## File: codes/Honeycomb spin 1/main.jl
```julia
using TensorKit,Random
include("../src/iPEPS.jl")

Lx = 3
Ly = 1
Latt = ZZPeriHoneycomb(Lx,Ly)
@save "Honeycomb spin 1/data/Latt_$(Lx)x$(Ly).jld2" Latt
Map = ZZPeriHoneycombMapping(Latt)


D = 6

sualgo = SimpleUpdate(
    truncdim(D) & truncbelow(1e-12),
    1e-4,
    2000,
    [0.1,0.01,],
    0.0,
    0.0
)

for h in 2.4
params = (J1 = -1.0, J3 = 1.0, K = 0.6, D = -3.0, h = h, θ = pi/18)
LocalSpace = TrivialSpinOne
xb,yb,zb = getxyzbonds(Latt)
H = let H = Hamiltonian(),proj = - sin(params.θ) * [1,1,-2] / sqrt(2) + cos(params.θ) * [1,1,1]/sqrt(3)
    addIntr2!(H, ineighbor(Latt), LocalSpace.SJ(params.J1 * diagm(ones(3))))
    addIntr2!(H, xb, params.K * LocalSpace.SxSx)
    addIntr2!(H, yb, params.K * LocalSpace.SySy)
    addIntr2!(H, zb, params.K * LocalSpace.SzSz)
    addIntr2!(H, ineighbor(Latt;level = 3), LocalSpace.SJ(params.J3 * diagm(ones(3))))
    addIntr1!(H, 1:length(Latt), params.D * (LocalSpace.Sh(proj))^2)
    addIntr1!(H, 1:length(Latt), - params.h * LocalSpace.Sc)
    initialize!(Map,H,LocalSpace.pspace)
end

# ψ = LGState(Map)
# initialize!(Map,ψ,LocalSpace.pspace)
ψ = LGState(Map,LocalSpace.pspace)

SU!(ψ,H,sualgo)

# H = let H = Hamiltonian()
#     addIntr2!(H, ineighbor(Latt), LocalSpace.SJ(params.J1 * diagm(ones(3))))
#     addIntr2!(H, ineighbor(Latt;level = 3), LocalSpace.SJ(params.J3 * diagm(ones(3))))
#     initialize!(Map,H,ℂ^2)
# end

# sualgo.τs = [0.01,0.001]
# SU!(ψ,H,sualgo)


O = let obs = Observable()
    addObs1!(obs,1:length(Latt),LocalSpace.Sx)
    addObs1!(obs,1:length(Latt),LocalSpace.Sy)
    addObs1!(obs,1:length(Latt),LocalSpace.Sz)
    # addObs2!(obs,ineighbor(Latt),LocalSpace.SxSx)
    # addObs2!(obs,ineighbor(Latt),LocalSpace.SySy)
    # addObs2!(obs,ineighbor(Latt),LocalSpace.SzSz)
    initialize!(Latt,obs)
end

calObs!(O,ψ)
data = Dict(
    "Obs" => O.values,
    "E" => measure(ψ,H,sualgo.trunc),
)

@save "Honeycomb spin 1/data/data_$(Lx)x$(Ly)_$(D)_$(params).jld2" data
@save "Honeycomb spin 1/data/ψ_$(Lx)x$(Ly)_$(D)_$(params).jld2" ψ

data["E"]
end
```

---

## File: codes/Honeycomb spin 1/plot_pattern.jl
```julia
include("../src/iPEPS.jl")

Lx = 3
Ly = 1
@load "Honeycomb spin 1/data/Latt_$(Lx)x$(Ly).jld2" Latt

D = 6
h = 2.4

params = (J1 = -1.0, J3 = 1.0, K = 0.6, D = -3.0, h = h, θ = pi/18)

@load "Honeycomb spin 1/data/data_$(Lx)x$(Ly)_$(D)_$(params).jld2" data

Sx,Sy,Sz = map(x -> map(y -> data["Obs"][y][x], 1:length(Latt)),1:3)
proj = - sin(params.θ) * [1,1,-2] / sqrt(2) + cos(params.θ) * [1,1,1]/sqrt(3)
Sp = sum(hcat(Sx,Sy,Sz) * proj,dims = 2)
figsize = (height = (Ly+1)*100, width = (Lx + 1)*100)

fig = Figure()
ax = Axis(fig[1,1];autolimitaspect = true,figsize...)

plotLatt!(ax,Latt;site = true,tplevel = (1,),sitelabel = false,
sitesize = 12*ones(length(Latt))
)

colors = get(colorschemes[:bwr],Sp,(-1,1))

for i in 1:length(Latt)
    arrowc!(ax,coordinate(Latt,i)...,0.0,0.8 *Sp[i],linewidth = 3.0,color = colors[i])
end

Colorbar(fig[1,2],colormap = :bwr,colorrange = (-1,1),label = L"S_z")

resize_to_layout!(fig)
display(fig)

save("Honeycomb spin 1/figures/pattern_$(Lx)x$(Ly)_$(D)_$(params).png",fig)
save("Honeycomb spin 1/figures/pattern_$(Lx)x$(Ly)_$(D)_$(params).pdf",fig)

data["E"]
# Sx

```

---

## File: codes/Honeycomb spin 1/plot_MH.jl
```julia
include("../src/iPEPS.jl")

Lx = 3
Ly = 1
@load "Honeycomb spin 1/data/Latt_$(Lx)x$(Ly).jld2" Latt

D = 3
lsh = 0:0.4:3.2
lsSp = zeros(length(lsh))
for (i,h) in enumerate(lsh)
params = (J1 = -1.0, J3 = 1.0,K = 0.6, D = -3.0, h = -h)

@load "Honeycomb spin 1/data/data_$(Lx)x$(Ly)_$(D)_$(params).jld2" data

Sx,Sy,Sz = map(x -> map(y -> data["Obs"][y][x], 1:length(Latt)),1:3)
Sc = -(Sx + Sy + Sz) / sqrt(3)
lsSp[i] = (sum(Sc)) / length(Latt)
end

lsSp

figsize = (height = 200, width = 400)

fig = Figure()
ax = Axis(fig[1,1];figsize...,
xlabel = L"h",ylabel = L"\mathbf{S}\cdot \mathbf{\hat{h}}")

lines!(ax,collect(extrema(lsh)),ones(2)/3,color = :grey,linestyle = :dash)
lines!(ax,lsh,lsSp,linewidth = 2,color = :red)

xlims!(ax,extrema(lsh))
ylims!(ax,0,1)

resize_to_layout!(fig)
display(fig)

save("Honeycomb spin 1/figures/MH_$(Lx)x$(Ly)_$(D)_$(params)_$(length(lsh)).png",fig)
save("Honeycomb spin 1/figures/MH_$(Lx)x$(Ly)_$(D)_$(params)_$(length(lsh)).pdf",fig)

# data["E"]
# sum(Sz) / length(Latt)
```

---

## File: codes/src/abstract type.jl
```julia
abstract type AbstractAlgorithm end
abstract type AbstractOperator end
abstract type AbstractState end
abstract type AbstractDirection end
abstract type AbstractLattice end
abstract type AbstractMapping end
# abstract type LatticeMapping <: AbstractMapping end

```

---

## File: codes/src/tools.jl
```julia


function stepτ(A::Float64)
    if A > 1e-3
        return 1e-1
    elseif 1e-3 ≥ A > 1e-5
        return 1e-2
    elseif 1e-5 ≥ A > 1e-7
        return 1e-3
    else
        return 1e-4
    end
end


function diagm(A::Pair{Int64, Vector{T}}) where T
    L = abs(A.first) + length(A.second)
    B = zeros(T,L,L)
    for i in 1:length(A.second)
        B[(A.first > 0 ? (i,abs(A.first) + i) : (abs(A.first) + i,i))...] = A.second[i]
    end
    return B
end
diagm(A::Vector) = diagm(0 => A)

Base.kron(A::AbstractTensorMap, B::AbstractTensorMap) = @tensor C[a, c; b, d] := A[a; b] * B[c; d]


trivial(::GradedSpace{I, D}) where {I, D} = GradedSpace{I,D}(TensorKit.SortedVectorDict(one(I) => 1), false)
trivial(::ComplexSpace) = ℂ^1

# function Base.diff(A::AbstractTensorMap, B::AbstractTensorMap)
#     if rank(A) == rank(B)
#         return norm(A - B)^2
#     elseif rank(A) > rank(B)
#         return norm(A - pad(B,codomain(A)))^2
#     else
#         return norm(B - pad(A,codomain(B)))^2
#     end
# end


# function pad(S::AbstractTensorMap, new_space::VectorSpace)
#     # 1. 创建一个全零的新张量，定义在更大的空间上
#     S_padded = zeros(eltype(S), new_space, new_space)
#     for (c, b) in blocks(S)
#         b_padded = block(S_padded, c)
#         dims = size(b)
#         b_padded[1:dims[1], 1:dims[2]] = b
#     end
#     return S_padded
# end

"""
    svd_dist_sq(S1::AbstractTensorMap, S2::AbstractTensorMap)

计算两个张量（支持对角张量 DiagonalTensorMap）之间的“距离”平方。
兼容 Symmetric (如 SU2) 和 Non-Symmetric (如 ComplexSpace) 情况。
"""
function Base.diff(S1::AbstractTensorMap, S2::AbstractTensorMap)
    dist_sq = 0.0
    
    # 1. 获取两个张量包含的所有量子数 (Sectors)
    # 使用 Set 进行快速查找 (O(1) lookup)
    secs1 = Set(blocksectors(S1))
    secs2 = Set(blocksectors(S2))
    
    # 取并集
    all_sectors = union(secs1, secs2)
    
    for c in all_sectors
        # 2. 检查 Sector 是否存在于各自的 Set 中
        b1_exists = c in secs1
        b2_exists = c in secs2
        
        if b1_exists && b2_exists
            b1 = block(S1, c)
            b2 = block(S2, c)
            dist_sq += _calc_block_dist(b1, b2)
            
        elseif b1_exists
            dist_sq += norm(block(S1, c))^2
        elseif b2_exists
            dist_sq += norm(block(S2, c))^2
        end
    end
    
    return dist_sq
end

# 辅助函数：计算两个 Block 之间的带 Padding 距离
function _calc_block_dist(b1::AbstractArray, b2::AbstractArray)
    # Case A: 两者都是 Vector (DiagonalTensorMap 的典型情况 - 奇异值)
    if b1 isa AbstractVector && b2 isa AbstractVector
        n1, n2 = length(b1), length(b2)
        n_min = min(n1, n2)
        
        # 两个向量在重叠部分的内积
        overlap = dot(view(b1, 1:n_min), view(b2, 1:n_min))
        
        return norm(b1)^2 + norm(b2)^2 - 2 * real(overlap)

    # Case B: 两者都是 Matrix (普通 TensorMap)
    elseif b1 isa AbstractMatrix && b2 isa AbstractMatrix
        r1, c1 = size(b1)
        r2, c2 = size(b2)
        r_min, c_min = min(r1, r2), min(c1, c2)
        
        # 两个矩阵在左上角重叠部分的内积
        overlap = dot(view(b1, 1:r_min, 1:c_min), view(b2, 1:r_min, 1:c_min))
        
        return norm(b1)^2 + norm(b2)^2 - 2 * real(overlap)
        
    else
        # Case C: 混合情况 (例如对角阵 vs 稠密阵)
        # 提取对角元进行计算
        v1 = b1 isa AbstractMatrix ? diag(b1) : b1
        v2 = b2 isa AbstractMatrix ? diag(b2) : b2
        return _calc_block_dist(v1, v2)
    end
end

manualGC() = GC.gc()

_fullize(A::Vector) = unique(vcat(A,_nn_reverse.(A)))

get_num_threads_julia() = Threads.nthreads()

```

---

## File: codes/src/iPEPS.jl
```julia
using LatticeUtilities
using JLD2,TimerOutputs
# using CairoMakie,LaTeXStrings,ColorSchemes
using TensorKit
import LinearAlgebra: BLAS 

include("abstract type.jl")

include("lattice/mapping.jl")
include("control/direction.jl")
include("control/scheme.jl")
include("control/algorithm.jl")
include("state/LG.jl")
include("operator/hamiltonian.jl")
include("observable/observable.jl")

include("tools.jl")

include("state/initialize.jl")
include("state/opeations.jl")

include("operator/addIntr.jl")
include("operator/initialize.jl")
include("operator/tools.jl")

include("observable/addObs.jl")
include("observable/calObs.jl")
include("observable/initialize.jl")
include("observable/operations.jl")

include("algorithm/SU.jl")
include("algorithm/Full SU.jl")
include("algorithm/Fast SU.jl")
include("algorithm/Dynamic SU.jl")
include("algorithm/contract.jl")

include("lattice/methods.jl")
include("lattice/simple lattice.jl")
include("lattice/composite lattice.jl")
include("lattice/tools.jl")
include("lattice/operations.jl")
# include("lattice/plot.jl")
include("lattice/geometry.jl")
include("lattice/tree.jl")

include("LocalSpace/spin.jl")



# include("")

```

---

## File: codes/src/algorithm/contract.jl
```julia


function invl(Γl′::AbstractTensorMap, λlu::AbstractTensorMap, λll::AbstractTensorMap, λld::AbstractTensorMap)
    iλlu, iλll, iλld = map(x -> inv(x),(λlu, λll, λld))
    @tensor Γl′[-1,-2,-3;-4,-5] = iλlu[-2,2] * iλll[5,-5] * iλld[4,-4] * Γl′[-1,2,-3,4,5]
    return Γl′
end

function invr(Γr′::AbstractTensorMap, λrr::AbstractTensorMap, λru::AbstractTensorMap, λrd::AbstractTensorMap)
    iλrr, iλru, iλrd = map(x -> inv(x),(λrr, λru, λrd))
    @tensor Γr′[-1,-2,-3;-4,-5] = iλrr[-1,1] * iλru[-2,2] * iλrd[4,-4] * Γr′[1,2,-3,4,-5]
    return Γr′
end

function invu(Γu′::AbstractTensorMap, λur::AbstractTensorMap, λuu::AbstractTensorMap, λul::AbstractTensorMap)
    iλur, iλuu, iλul = map(x -> inv(x),(λur, λuu, λul))
    @tensor Γu′[-1,-2,-3;-4,-5] = iλur[-1,1] * iλuu[-2,2] * iλul[5,-5] * Γu′[1,2,-3,-4,5]
    return Γu′
end
function invd(Γd′::AbstractTensorMap, λdr::AbstractTensorMap, λdd::AbstractTensorMap, λdl::AbstractTensorMap)
    iλdr, iλdd, iλdl = map(x -> inv(x),(λdr, λdd, λdl))
    @tensor Γd′[-1,-2,-3;-4,-5] = iλdr[-1,1] * iλdd[4,-4] * iλdl[5,-5] * Γd′[1,-2,-3,4,5]
    return Γd′
end

function Γcontractlr(Γl′::AbstractTensorMap, Γr′::AbstractTensorMap)
    @tensor tmp[-1,-2,-3,-4,-5;-6,-7,-8] ≔ Γl′[1,-3,-5,-7,-8] * Γr′[-1,-2,-4,-6,1]
    return tmp
end

function Γcontractud(Γd′::AbstractTensorMap,Γu′::AbstractTensorMap)
    @tensor tmp[-1,-2,-3,-4,-5;-6,-7,-8] ≔ Γu′[-2,-3,-5,1,-8] * Γd′[-1,1,-4,-6,-7]
    return tmp
end

function actionlr(tmp::AbstractTensorMap, O::AbstractTensorMap{T,S,2,2}) where {T,S}
    @tensor tmp′[-1,-2,-3,-4,-5;-6,-7,-8] ≔ tmp[-1,-2,-3,1,2,-6,-7,-8] * O[-5,-4,2,1]
    return tmp′
end

function actionlr(tmp::AbstractTensorMap, O::AbstractTensorMap{T,S,3,2}) where {T,S}
    @tensor tmp′[-1,-2,-3,-4,-5,-9;-6,-7,-8] ≔ tmp[-1,-2,-3,1,2,-6,-7,-8] * O[-5,-4,-9,2,1]
    return tmp′
end

function actionud(tmp::AbstractTensorMap, O::AbstractTensorMap{T,S,2,2}) where {T,S}
    @tensor tmp′[-1,-2,-3,-4,-5;-6,-7,-8] ≔ tmp[-1,-2,-3,1,2,-6,-7,-8] * O[-4,-5,1,2]
    return tmp′
end

function actionud(tmp::AbstractTensorMap, O::AbstractTensorMap{T,S,3,2}) where {T,S}
    @tensor tmp′[-1,-2,-3,-4,-5,-9;-6,-7,-8] ≔ tmp[-1,-2,-3,1,2,-6,-7,-8] * O[-4,-5,-9,1,2]
    return tmp′
end

λΓcontract(Γ::AbstractTensorMap, λr::AbstractTensorMap, λu::AbstractTensorMap, λd::AbstractTensorMap, λl::AbstractTensorMap) = (@tensor Γ′[-1,-2,-3;-4,-5] ≔ λr[-1,1] * λu[-2,2] * λl[5,-5] * λd[4,-4] * Γ[1,2,-3,4,5])
λΓ2M(Γ::AbstractTensorMap, λr::AbstractTensorMap, λu::AbstractTensorMap, λd::AbstractTensorMap, λl::AbstractTensorMap) = λΓcontract(Γ,sqrt(λr),sqrt(λu),sqrt(λd),sqrt(λl))

```

---

## File: codes/src/algorithm/Fast SU.jl
```julia

function _SUupdate!(ψ::LGState, O::AbstractTensorMap, i::Int64, j::Int64, ::UP, algo::SimpleUpdate{FastSU})
    to = TimerOutput()
    Γu, _, _, λud, _ = ψ[j]
    Γd, _, λdu, _, _ = ψ[i]

    isλud = inv(sqrt(λud))
    isλdu = inv(sqrt(λdu))
    @timeit to "λ-Γ contract" (@tensor Γu′[-1,-2,-3;-4,-5] ≔ Γu[-1,-2,-3,1,-5] * isλud[1,-4])
    @timeit to "λ-Γ contract" (@tensor Γd′[-1,-2,-3;-4,-5] ≔ Γd[-1,1,-3,-4,-5] * isλdu[-2,1])

    @timeit to "kernalize" DΓ,K,UΓ = kernalize(Γd′,Γu′,UP())

    @timeit to "action" C = action(K,exp(- algo.τ * O))
    @timeit to "measure" ΔE = real(_inner(action(K,O),K))
    @timeit to "svd" U,Λ,V,ϵ_trunc = tsvd(C,(1,2),(3,4);trunc = algo.trunc)

    @timeit to "dekernalize" Γd′ = dekernalize(DΓ,V,UP())
    @timeit to "dekernalize" Γu′ = dekernalize(UΓ,U,DOWN())

    Λ = normalize(Λ)
    ϵ_λ = diff(ψ[i][3],Λ)

    @timeit to "λ-Γ contract" (@tensor Γu′[-1,-2,-3;-4,-5] = Γu′[-1,-2,-3,1,-5] * Λ[1,-4])
    @timeit to "λ-Γ contract" (@tensor Γd′[-1,-2,-3;-4,-5] = Γd′[-1,1,-3,-4,-5] * Λ[-2,1])

    replace!(ψ,Λ,i,UP())
    replace!(ψ,Γu′,j)
    replace!(ψ,Γd′,i)

    return ψ, ϵ_trunc^2, ϵ_λ, ΔE, to
end

function _SUupdate!(ψ::LGState, O::AbstractTensorMap, i::Int64, j::Int64, ::RIGHT, algo::SimpleUpdate{FastSU})
    to = TimerOutput()
    Γl, λlr, _, _, _ = ψ[i]
    Γr, _, _, _, λrl = ψ[j]

    isλlr = inv(sqrt(λlr))
    isλrl = inv(sqrt(λrl))
    @timeit to "λ-Γ contract" (@tensor Γl′[-1,-2,-3;-4,-5] ≔ Γl[1,-2,-3,-4,-5] * isλlr[-1,1])
    @timeit to "λ-Γ contract" (@tensor Γr′[-1,-2,-3;-4,-5] ≔ Γr[-1,-2,-3,-4,1] * isλrl[1,-5])

    @timeit to "kernalize" LΓ,K,RΓ = kernalize(Γl′,Γr′,RIGHT())

    @timeit to "action" C = action(K,exp(- algo.τ * O))
    @timeit to "measure" ΔE = real(_inner(action(K,O),K))
    @timeit to "svd" U,Λ,V,ϵ_trunc = tsvd(C,(1,2),(3,4);trunc = algo.trunc)
    
    @timeit to "dekernalize" Γl′ = dekernalize(LΓ,V,RIGHT())
    @timeit to "dekernalize" Γr′ = dekernalize(RΓ,U,LEFT())

    Λ = normalize(Λ)
    ϵ_λ = diff(ψ[i][2], Λ)

    @timeit to "λ-Γ contract" (@tensor Γl′[-1,-2,-3;-4,-5] = Γl′[1,-2,-3,-4,-5] * Λ[-1,1])
    @timeit to "λ-Γ contract" (@tensor Γr′[-1,-2,-3;-4,-5] = Γr′[-1,-2,-3,-4,1] * Λ[1,-5])

    replace!(ψ,Λ,i,RIGHT())
    replace!(ψ,Γl′,i)
    replace!(ψ,Γr′,j)

    return ψ, ϵ_trunc^2, ϵ_λ, ΔE, to
end


function _SUupdate!(ψ::LGState, O::AbstractTensorMap, i::Int64, algo::SimpleUpdate{FastSU})
    to = TimerOutput()
    eO = exp(- algo.τ * O)
    Γ = ψ[i][1]
    @timeit to "action" @tensor Γ′[-1,-2,-3;-4,-5] ≔ Γ[-1,-2,1,-4,-5] * eO[-3,1]
    @timeit to "measure" ΔE = real(ψ[i][1] |> x -> _inner(x,O,x))
    replace!(ψ,normalize(Γ′),i)
    return ψ, 0.0, 0.0, ΔE, to
end
```

---

## File: codes/src/algorithm/Dynamic SU.jl
```julia

function _SUupdate!(ψ::LGState, O::AbstractTensorMap, i::Int64, j::Int64, d::AbstractDirection, algo::SimpleUpdate{DynamicSU})
    if algo.scheme.count > algo.scheme.N 
        return _SUupdate!(ψ,O,i,j,d,SimpleUpdate(FullSU(),algo))
    else
        return _SUupdate!(ψ,O,i,j,d,SimpleUpdate(FastSU(),algo))
    end
end

function _SUupdate!(ψ::LGState, O::AbstractTensorMap, i::Int64, algo::SimpleUpdate{DynamicSU})
    if algo.scheme.count > algo.scheme.N 
        return _SUupdate!(ψ,O,i,SimpleUpdate(FullSU(),algo))
    else
        return _SUupdate!(ψ,O,i,SimpleUpdate(FastSU(),algo))
    end
end

function _swap!(ψ::LGState,i::Int64,j::Int64,d::AbstractDirection,algo::SimpleUpdate{DynamicSU})
    if algo.scheme.count > algo.scheme.N 
        return _swap!(ψ,i,j,d,SimpleUpdate(FullSU(),algo))
    else
        return _swap!(ψ,i,j,d,SimpleUpdate(FastSU(),algo))
    end
end

```

---

## File: codes/src/algorithm/SU.jl
```julia
function SU!(ψ::LGState, H::Hamiltonian, algo::SimpleUpdate{Sch};
    showperstep::Int64 = 500) where Sch
    to = TimerOutput()
    if Sch <: FastSU || (Sch <:DynamicSU && algo.scheme.N > 0 )
        @timeit to "merge_λ" merge_λ!(ψ)
    end

    for (iτ,τ) in enumerate(algo.τs)
        tmpto = TimerOutput()
        algo.τ = τ
        algo.N = algo.Ns[iτ]
        E = 0.0
        ΔE = 0.0
        tol = 0.0
        ϵ = 0.0
        Sch <:DynamicSU && (algo.scheme.count += 1)
        
        for i in 1:algo.N
            ϵ,tol,E′,localto = _SUupdate!(ψ,H,algo;seed = i)
            ΔE,E = E′ - E, E′
            merge!(tmpto,localto)

            tol < τ * algo.tol && break
            if i == algo.N
                println("SimpleUpdate update not converged!")
            end
            if mod(i,showperstep) == 0
                show(tmpto;title = "τ = $(τ) - $(i)/$(algo.N)")
                println("\nE = $(E), ΔE/|E| = $(ΔE / abs(E)), TruncErr = $(ϵ), λErr = $(tol)")
                flush(stdout)
            end
        end
        
        @timeit to "GC" manualGC()
        (Sch <:DynamicSU && iτ == algo.scheme.N) && (@timeit tmpto "dismerge_λ" dismerge_λ!(ψ))
        merge!(to,tmpto)
        show(to;title = "Simple Update")
        println("\nE = $(E), ΔE/|E| = $(ΔE / abs(E)), TruncErr = $(ϵ), λErr = $(tol)")
        flush(stdout)
    end
    Sch <: FastSU && dismerge_λ!(ψ)
    return ψ
end

# _SUupdate!(ψ::LGState, O::AbstractTensorMap, i::Int64, j::Int64, ::LEFT, algo::SimpleUpdate) = _SUupdate!(ψ , O,j,i,RIGHT(),algo)
# _SUupdate!(ψ::LGState, O::AbstractTensorMap, i::Int64, j::Int64, ::DOWN, algo::SimpleUpdate) = _SUupdate!(ψ , O,j,i,UP(),algo)
_SUupdate!(ψ::LGState, O::AbstractTensorMap, i::Int64, j::Int64, ::LEFT, algo::SimpleUpdate{T}) where T <: Union{FastSU,FullSU} = _SUupdate!(ψ , _swap_gate(ψ.pspace) * O * _swap_gate(ψ.pspace),j,i,RIGHT(),algo)
_SUupdate!(ψ::LGState, O::AbstractTensorMap, i::Int64, j::Int64, ::DOWN, algo::SimpleUpdate{T}) where T <: Union{FastSU,FullSU} = _SUupdate!(ψ , _swap_gate(ψ.pspace) * O * _swap_gate(ψ.pspace),j,i,UP(),algo)

function _SUupdate!(ψ::LGState, H::Hamiltonian, algo::SimpleUpdate;seed::Int64 = 1)
    ϵ_trunc_tol = 0.0
    ϵ_λ_tol = 0.0
    E = 0.0
    sites1 = collect(keys(H.H1))
    to = TimerOutput()

    Nthr = get_num_threads_julia()
    if Nthr > 1 && algo.ismultithreading
        for items in (H.partition)
            n_blas = min(max(1, div(Nthr, length(items))), 8)
            BLAS.set_num_threads(n_blas)

            thread_buffers = [[TimerOutput(),0.0,0.0,0.0,[]] for _ in 1:Nthr]

            Threads.@threads for ((i,vi),(j,vj)) in items
                tid = Threads.threadid()
                thrto = thread_buffers[tid][1]
                Heff = H.H2[((i,vi),(j,vj))]

                @timeit thrto "build Heff" begin
                    if i in keys(H.H1)
                        H1 = O1_2_O2_l(H.H1[i],H.pspace) / H.coordination[i]
                        Heff += H1
                    end

                    if j in keys(H.H1)
                        H1 = O1_2_O2_r(H.H1[j],H.pspace) / H.coordination[j]
                        Heff += H1
                    end
                end

                norm(Heff) < 1e-12 && continue
                if haskey(ψ.nn2d,((i,vi),(j,vj)))
                    @timeit thrto "update2!" _,ϵ_trunc,ϵ_λ,ΔE,localto = _SUupdate!(ψ,Heff,i,j,ψ.nn2d[(i,vi),(j,vj)], algo)
                    merge!(thrto,localto;tree_point = ["update2!"])
                else
                    # swap int
                    paths = H.nnnpath[((i,vi),(j,vj))]
                    path = paths[mod(seed,length(paths)) + 1]
                    # path = paths[1]
                    @timeit thrto "swap!" _swap!(ψ,path[1:end-1],algo)
                    (j′,vj′),(i′,vi′) = path[end-1:end]
                    @timeit thrto "update2!" _,ϵ_trunc,ϵ_λ,ΔE,localto = _SUupdate!(ψ,Heff,i′,j′,ψ.nn2d[(i′,vi′),(j′,vj′)], algo)
                    @timeit thrto "swap!" _swap!(ψ,reverse(path[1:end-1]),algo)
                    merge!(thrto,localto;tree_point = ["update2!"])
                end

                thread_buffers[tid][2] += ϵ_trunc
                thread_buffers[tid][3] += ϵ_λ
                thread_buffers[tid][4] += ΔE
                thread_buffers[tid][5] = [i,j]
                # merge!()
            end
            for bf in thread_buffers
                merge!(to,bf[1])
                ϵ_trunc_tol += bf[2]
                ϵ_λ_tol += bf[3]
                E += bf[4]
                setdiff!(sites1,bf[5])
            end
        end

    else
        for (((i,vi),(j,vj)),Heff) in (collect(H.H2))
            setdiff!(sites1,[i,j])

            @timeit to "build Heff" begin
                if i in keys(H.H1)
                    H1 = O1_2_O2_l(H.H1[i],H.pspace) / H.coordination[i]
                    Heff += H1
                end

                if j in keys(H.H1)
                    H1 = O1_2_O2_r(H.H1[j],H.pspace) / H.coordination[j]
                    Heff += H1
                end
            end

            norm(Heff) < 1e-12 && continue
            if haskey(ψ.nn2d,((i,vi),(j,vj)))
                @timeit to "update2!" _,ϵ_trunc,ϵ_λ,ΔE,localto = _SUupdate!(ψ,Heff,i,j,ψ.nn2d[(i,vi),(j,vj)], algo)
                merge!(to,localto;tree_point = ["update2!"])
            else
                # swap int
                paths = H.nnnpath[((i,vi),(j,vj))]
                path = paths[mod(seed,length(paths)) + 1]
                # path = paths[1]
                @timeit to "swap!" _swap!(ψ,path[1:end-1],algo)
                (j′,vj′),(i′,vi′) = path[end-1:end]
                @timeit to "update2!" _,ϵ_trunc,ϵ_λ,ΔE,localto = _SUupdate!(ψ,Heff,i′,j′,ψ.nn2d[(i′,vi′),(j′,vj′)], algo)
                @timeit to "swap!" _swap!(ψ,reverse(path[1:end-1]),algo)
                merge!(to,localto;tree_point = ["update2!"])
            end

            ϵ_trunc_tol += ϵ_trunc
            ϵ_λ_tol += ϵ_λ
            E += ΔE
        end
    end

    for i in sites1
        norm(H.H1[i]) < 1e-12 && continue
        @timeit to "update1!" _,ϵ_trunc,ϵ_λ,ΔE,localto = _SUupdate!(ψ,H.H1[i],i, algo)
        merge!(to,localto;tree_point = ["update1!"])
        ϵ_trunc_tol += ϵ_trunc
        ϵ_λ_tol += ϵ_λ
        E += ΔE
    end

    return ϵ_trunc_tol / length(ψ), ϵ_λ_tol / length(ψ), E, to
end
```

---

## File: codes/src/algorithm/Full SU.jl
```julia

function _SUupdate!(ψ::LGState, O::AbstractTensorMap, i::Int64, j::Int64, ::UP, algo::SimpleUpdate{FullSU})
    to = TimerOutput()
    Γu, λur, λuu, λud, λul = ψ[j]
    Γd, λdr, λdu, λdd, λdl = ψ[i]

    @timeit to "λ-Γ contract" Γu′ = λΓcontract(Γu, λur, λuu, sqrt(λud), λul)
    @timeit to "λ-Γ contract" Γd′ = λΓcontract(Γd, λdr, sqrt(λdu), λdd, λdl)

    @timeit to "kernalize" DΓ,K,UΓ = kernalize(Γd′,Γu′,UP())

    @timeit to "action" C = action(K,exp(- algo.τ * O))
    @timeit to "measure" ΔE = real(_inner(action(K,O),K))
    @timeit to "svd" U,Λ,V,ϵ_trunc = tsvd(C,(1,2),(3,4);trunc = algo.trunc)

    @timeit to "dekernalize" Γd′ = dekernalize(DΓ,V,UP())
    @timeit to "dekernalize" Γu′ = dekernalize(UΓ,U,DOWN())

    Λ = normalize(Λ)
    ϵ_λ = diff(ψ[i][3],Λ)

    replace!(ψ,Λ,i,UP())
    replace!(ψ,invu(Γu′,λur, λuu, λul),j)
    replace!(ψ,invd(Γd′,λdr, λdd, λdl),i)

    return ψ, ϵ_trunc^2, ϵ_λ, ΔE, to
end

function _SUupdate!(ψ::LGState, O::AbstractTensorMap, i::Int64, j::Int64, ::RIGHT, algo::SimpleUpdate{FullSU})
    to = TimerOutput()
    Γl, λlr, λlu, λld, λll = ψ[i]
    Γr, λrr, λru, λrd, λrl = ψ[j]

    @timeit to "λ-Γ contract" Γl′ = λΓcontract(Γl, sqrt(λlr), λlu, λld, λll)
    @timeit to "λ-Γ contract" Γr′ = λΓcontract(Γr, λrr, λru, λrd, sqrt(λrl))

    @timeit to "kernalize" LΓ,K,RΓ = kernalize(Γl′,Γr′,RIGHT())

    @timeit to "action" C = action(K,exp(- algo.τ * O))
    @timeit to "measure" ΔE = real(_inner(action(K,O),K))
    @timeit to "svd" U,Λ,V,ϵ_trunc = tsvd(C,(1,2),(3,4);trunc = algo.trunc)
    
    @timeit to "dekernalize" Γl′ = dekernalize(LΓ,V,RIGHT())
    @timeit to "dekernalize" Γr′ = dekernalize(RΓ,U,LEFT())

    Λ = normalize(Λ)
    ϵ_λ = diff(ψ[i][2], Λ)

    replace!(ψ,Λ,i,RIGHT())
    replace!(ψ,invl(Γl′,λlu, λll, λld),i)
    replace!(ψ,invr(Γr′,λrr, λru, λrd),j)

    return ψ, ϵ_trunc^2, ϵ_λ, ΔE, to
end


function _SUupdate!(ψ::LGState, O::AbstractTensorMap, i::Int64, algo::SimpleUpdate{FullSU})
    to = TimerOutput()
    eO = exp(- algo.τ * O)
    Γ = ψ[i][1]
    @timeit to "action" @tensor Γ′[-1,-2,-3;-4,-5] ≔ Γ[-1,-2,1,-4,-5] * eO[-3,1]
    @timeit to "measure" ΔE = real(λΓcontract(ψ[i]...) |> x -> _inner(x,O,x))
    replace!(ψ,normalize(Γ′),i)
    return ψ, 0.0, 0.0, ΔE, to
end
```

---

## File: codes/src/state/LG.jl
```julia

# aux Latt: nn2d. nntable
mutable struct LGState{L,Lx,Ly} <: AbstractState
    Γ::Vector{AbstractTensorMap}
    λ::Vector{AbstractTensorMap}
    # nnsites::Tuple
    nntable::Dict{Tuple,Tuple}
    nn2d::Dict{Tuple,AbstractDirection}
    λindex::Tuple
    pspace::ElementarySpace
    function LGState(Latt::AbstractLattice)
        return new{length(Latt),size(Latt)...}(Vector{AbstractTensorMap}(),Vector{AbstractTensorMap}(),Dict{Tuple,Tuple}(),Dict{Tuple,AbstractDirection}(),(),ℂ^1)
    end
    LGState(Map::LatticeMapping) = LGState(Map.auxLatt)
end

Base.length(::LGState{L}) where L = L
Base.size(::LGState{L, Lx, Ly}) where {L, Lx,Ly} = (Lx,Ly)


Base.getindex(ψ::LGState, i::Int64) = ψ.Γ[i],map(x -> ψ.λ[x],ψ.λindex[i])...
_λindex(ψ::LGState, i::Int64, nn2λ::Dict) = map(x -> _λindex(ψ,i,x,nn2λ), (RIGHT(),UP(),DOWN(),LEFT()))
_λindex(ψ::LGState, i::Int64, d::AbstractDirection, nn2λ::Dict) = nn2λ[((i,[0,0]),ψ.nntable[(i,[0,0]),d])]


function Base.replace!(ψ::LGState, Γ::AbstractTensorMap, i::Int64)
    ψ.Γ[i] = Γ
end
Base.replace!(ψ::LGState, λ::AbstractTensorMap, i::Int64, ::RIGHT) = (ψ.λ[ψ.λindex[i][1]] = λ)
Base.replace!(ψ::LGState, λ::AbstractTensorMap, i::Int64, ::UP) = (ψ.λ[ψ.λindex[i][2]] = λ)
Base.replace!(ψ::LGState, λ::AbstractTensorMap, i::Int64, ::DOWN) = (ψ.λ[ψ.λindex[i][3]] = λ)
Base.replace!(ψ::LGState, λ::AbstractTensorMap, i::Int64, ::LEFT) = (ψ.λ[ψ.λindex[i][4]] = λ)
Base.replace!(ψ::LGState, λs::Tuple, i::Int64, ds::Tuple = (RIGHT(),UP(),DOWN(),LEFT())) = map(x -> replace!(ψ,λs[x],i,ds[x]), 1:4)

```

---

## File: codes/src/state/opeations.jl
```julia

function kernalize(Γl′::AbstractTensorMap,Γr′::AbstractTensorMap,::RIGHT)
    L,LΓ = rightorth(Γl′,(1,3),(2,4,5))
    RΓ,R = leftorth(Γr′,(1,2,4),(3,5))
    R = permute(R,(1,2),(3,))
    return permute(LΓ,(1,2),(3,4)), (@tensor C[-1,-2,-3;-4] ≔ L[1,-3,-4] * R[-1,-2,1]) ,permute(RΓ,(1,2),(3,4))
end

function kernalize(Γd′::AbstractTensorMap,Γu′::AbstractTensorMap,::UP)
    D,DΓ = rightorth(Γd′,(2,3),(1,4,5))
    UΓ,U = leftorth(Γu′,(1,2,5),(3,4))
    return permute(DΓ,(2,1),(3,4)), (@tensor C[-1,-2,-3;-4] ≔ D[1,-3,-4] * U[-1,-2,1]) ,permute(UΓ,(1,2),(4,3))
end

dekernalize(A::AbstractTensorMap{T,S,2,2}, B::AbstractTensorMap, ::RIGHT) where {T,S} = @tensor C[-1,-2,-3;-4,-5] ≔ A[1,-2,-4,-5] * B[-1,-3,1]
dekernalize(A::AbstractTensorMap{T,S,2,2}, B::AbstractTensorMap, ::LEFT) where {T,S} = @tensor C[-1,-2,-3;-4,-5] ≔ A[-1,-2,-4,1] * B[1,-3,-5]
dekernalize(A::AbstractTensorMap{T,S,2,2}, B::AbstractTensorMap, ::UP) where {T,S} = @tensor Γd′[-1,-2,-3;-4,-5] ≔ A[-1,1,-4,-5] * B[-2,-3,1]
dekernalize(A::AbstractTensorMap{T,S,2,2}, B::AbstractTensorMap, ::DOWN) where {T,S} = @tensor Γu′[-1,-2,-3;-4,-5] ≔ A[-1,-2,1,-5] * B[1,-3,-4]

function _swap!(ψ::LGState,i::Int64,j::Int64,::RIGHT,algo::SimpleUpdate{FastSU})
    to = TimerOutput()
    Γl, λlr, _, _, _ = ψ[i]
    Γr, _, _, _, λrl = ψ[j]

    isλlr = inv(sqrt(λlr))
    isλrl = inv(sqrt(λrl))
    @timeit to "λ-Γ contract" (@tensor Γl′[-1,-2,-3;-4,-5] ≔ Γl[1,-2,-3,-4,-5] * isλlr[-1,1])
    @timeit to "λ-Γ contract" (@tensor Γr′[-1,-2,-3;-4,-5] ≔ Γr[-1,-2,-3,-4,1] * isλrl[1,-5])

    LΓ,K,RΓ = kernalize(Γl′,Γr′,RIGHT())
    SW = _swap_gate(ψ.pspace)
    K = action(K,SW)
    U,Λ,V,ϵ = tsvd(K,(1,2),(3,4);trunc = algo.trunc)
    Γl′ = dekernalize(LΓ,V,RIGHT())
    Γr′ = dekernalize(RΓ,U,LEFT())
    Λ = normalize(Λ)
    
    @timeit to "λ-Γ contract" (@tensor Γl′[-1,-2,-3;-4,-5] = Γl′[1,-2,-3,-4,-5] * Λ[-1,1])
    @timeit to "λ-Γ contract" (@tensor Γr′[-1,-2,-3;-4,-5] = Γr′[-1,-2,-3,-4,1] * Λ[1,-5])

    replace!(ψ,Λ,i,RIGHT())
    replace!(ψ,Γl′,i)
    replace!(ψ,Γr′,j)
    return ψ
end

function _swap!(ψ::LGState,i::Int64,j::Int64,::UP,algo::SimpleUpdate{FastSU})
    to = TimerOutput()
    Γu, _, _, λud, _ = ψ[j]
    Γd, _, λdu, _, _ = ψ[i]

    isλud = inv(sqrt(λud))
    isλdu = inv(sqrt(λdu))
    @timeit to "λ-Γ contract" (@tensor Γu′[-1,-2,-3;-4,-5] ≔ Γu[-1,-2,-3,1,-5] * isλud[1,-4])
    @timeit to "λ-Γ contract" (@tensor Γd′[-1,-2,-3;-4,-5] ≔ Γd[-1,1,-3,-4,-5] * isλdu[-2,1])

    DΓ,K,UΓ = kernalize(Γd′,Γu′,UP())
    SW = _swap_gate(ψ.pspace)
    K = action(K,SW)
    U,Λ,V,_ = tsvd(K,(1,2),(3,4);trunc = algo.trunc)
    Γd′ = dekernalize(DΓ,V,UP())
    Γu′ = dekernalize(UΓ,U,DOWN())
    Λ = normalize(Λ)

    @timeit to "λ-Γ contract" (@tensor Γu′[-1,-2,-3;-4,-5] = Γu′[-1,-2,-3,1,-5] * Λ[1,-4])
    @timeit to "λ-Γ contract" (@tensor Γd′[-1,-2,-3;-4,-5] = Γd′[-1,1,-3,-4,-5] * Λ[-2,1])

    replace!(ψ,Λ,i,UP())
    replace!(ψ,Γu′,j)
    replace!(ψ,Γd′,i)
    return ψ
end

function _swap!(ψ::LGState,i::Int64,j::Int64,::RIGHT,algo::SimpleUpdate{FullSU})
    Γl, λlr, λlu, λld, λll = ψ[i]
    Γr, λrr, λru, λrd, λrl = ψ[j]

    Γl′ = λΓcontract(Γl, sqrt(λlr), λlu, λld, λll)
    Γr′ = λΓcontract(Γr, λrr, λru, λrd, sqrt(λrl))

    LΓ,K,RΓ = kernalize(Γl′,Γr′,RIGHT())
    SW = _swap_gate(ψ.pspace)
    K = action(K,SW)
    U,Λ,V,ϵ = tsvd(K,(1,2),(3,4);trunc = algo.trunc)
    Γl′ = dekernalize(LΓ,V,RIGHT())
    Γr′ = dekernalize(RΓ,U,LEFT())
    Λ = normalize(Λ)
    replace!(ψ,invl(Γl′,λlu, λll, λld),i)
    replace!(ψ,invr(Γr′,λrr, λru, λrd),j)
    replace!(ψ,Λ,i,RIGHT())
    return ψ
end

function _swap!(ψ::LGState,i::Int64,j::Int64,::UP,algo::SimpleUpdate{FullSU})
    Γu, λur, λuu, λud, λul = ψ[j]
    Γd, λdr, λdu, λdd, λdl = ψ[i]

    Γu′ = λΓcontract(Γu, λur, λuu, sqrt(λud), λul)
    Γd′ = λΓcontract(Γd, λdr, sqrt(λdu), λdd, λdl)

    DΓ,K,UΓ = kernalize(Γd′,Γu′,UP())
    SW = _swap_gate(ψ.pspace)
    K = action(K,SW)
    U,Λ,V,_ = tsvd(K,(1,2),(3,4);trunc = algo.trunc)
    Γd′ = dekernalize(DΓ,V,UP())
    Γu′ = dekernalize(UΓ,U,DOWN())
    Λ = normalize(Λ)

    replace!(ψ,Λ,i,UP())
    replace!(ψ,invu(Γu′,λur, λuu, λul),j)
    replace!(ψ,invd(Γd′,λdr, λdd, λdl),i)
    return ψ
end

_swap!(ψ::LGState,i::Int64,j::Int64,::DOWN,algo::SimpleUpdate{T}) where T <: Union{FastSU,FullSU} = _swap!(ψ,j,i,UP(),algo)
_swap!(ψ::LGState,i::Int64,j::Int64,::LEFT,algo::SimpleUpdate{T}) where T <: Union{FastSU,FullSU} = _swap!(ψ,j,i,RIGHT(),algo)

# _swap!(ψ::LGState,i::Int64,j::Int64,d::AbstractDirection,trunc::TruncationScheme) = _swap!(ψ,i,j,d,SimpleUpdate(trunc))

function _swap!(ψ::LGState,path::Tuple,algo::SimpleUpdate)
    for k in 1:length(path)-1
        (i,vi),(j,vj) = path[k:k+1]
        _swap!(ψ,i,j,ψ.nn2d[((i,[0,0]),(j,vj-vi))],algo)
    end
    return ψ
end

_check_λ_index(ψ::LGState,i::Int64,j::Int64,::RIGHT) = (@assert ψ.λindex[i][1] == ψ.λindex[j][4] "λ index not compatible")
_check_λ_index(ψ::LGState,i::Int64,j::Int64,::LEFT) = (@assert ψ.λindex[i][4] == ψ.λindex[j][1] "λ index not compatible")
_check_λ_index(ψ::LGState,i::Int64,j::Int64,::UP) = (@assert ψ.λindex[i][2] == ψ.λindex[j][3] "λ index not compatible")
_check_λ_index(ψ::LGState,i::Int64,j::Int64,::DOWN) = (@assert ψ.λindex[i][3] == ψ.λindex[j][2] "λ index not compatible")
function _check_λ_index(ψ::LGState)
    for (((i,_),(j,_)),d) in ψ.nn2d
        _check_λ_index(ψ,i,j,d)
    end
end

function merge_λ!(ψ)
    for i in 1:length(ψ)
        replace!(ψ, λΓcontract(ψ[i]...),i)
    end
    return ψ
end

function dismerge_λ!(ψ)
    for i in 1:length(ψ)
        replace!(ψ, λΓcontract(ψ[i][1],inv.(ψ[i][2:5])...),i)
    end
    return ψ
end


```

---

## File: codes/src/state/initialize.jl
```julia
initialize!(Map::LatticeMapping,ψ::LGState,pspace::ElementarySpace,aspace::ElementarySpace = trivial(pspace)) = initialize!(Map.auxLatt,ψ,pspace,aspace)

# aux Latt: nbs 
function initialize!(Latt::AbstractLattice,ψ::LGState,pspace::ElementarySpace,aspace::ElementarySpace = trivial(pspace))
    nbs = ineighbor(Latt)
    ψ.Γ = [rand(ComplexF64, aspace ⊗ aspace ⊗ pspace, aspace ⊗ aspace) for _ in 1:length(Latt)]
    ψ.λ = [normalize(rand(ComplexF64, aspace, aspace)) for _ in 1:length(nbs)]
    # ψ.nnsites = Tuple(neighborsites_pbc(Latt))
    ψ.pspace = pspace
    ψ.nntable,ψ.nn2d = build_direction_table(Latt)

    nn2λ = Dict()
    for (i,n) in enumerate(nbs)
        nn2λ[n] = i
        nn2λ[_nn_reverse(n)] = i
    end
    # ψ.nn2d = 
    
    λindex = []
    for i in 1:length(Latt)
        push!(λindex,_λindex(ψ,i,nn2λ))
    end
    ψ.λindex = Tuple(λindex)
    _check_λ_index(ψ)

    return ψ
end

```

---

## File: codes/src/lattice/mapping.jl
```julia
_ZZHC_index(phyLatt::AbstractLattice) = Tuple(sort(1:length(phyLatt);by = x -> coordinate(phyLatt,x)[2]))
_XCTria_index(phyLatt::AbstractLattice) = Tuple(1:length(phyLatt))
function _Kagome_index(phyLatt::AbstractLattice)
    totalsite = convert(Vector{Any},sort(1:length(phyLatt);by = x -> coordinate(phyLatt,x)[2]))
    othersite = collect(length(phyLatt) + 1:length(phyLatt) + *(size(phyLatt)...))
    L = length(othersite)
    # end
    for (ind,i) in enumerate(totalsite)
        isempty(othersite) && break
        i > length(Latt) && continue 
        Latt[i][1] == 3 && (totalsite[ind] = [i,popfirst!(othersite)])
    end
    return Tuple(vcat(totalsite...))
end

mutable struct LatticeMapping <: AbstractMapping
    phyLatt::AbstractLattice
    auxLatt::AbstractLattice
    # state::AbstractLattice
    # hamiltonian::AbstractLattice
    nnpairs::Vector
    banbonds::Vector
end

function ZZPeriHoneycombMapping(phyLatt::AbstractLattice)
    auxLatt = PeriSqua((2 .* size(phyLatt))...,_ZZHC_index(phyLatt))
    aux_nnpairs = _fullize(ineighbor(auxLatt))
    phy_nnpairs = _fullize(ineighbor(phyLatt))
    return LatticeMapping(phyLatt,auxLatt,intersect(aux_nnpairs, phy_nnpairs),setdiff(aux_nnpairs,phy_nnpairs))
end

function XCPeriTriaMapping(phyLatt::AbstractLattice)
    auxLatt = PeriSqua((size(phyLatt))...,_XCTria_index(phyLatt))
    aux_nnpairs = _fullize(ineighbor(auxLatt))
    phy_nnpairs = _fullize(ineighbor(phyLatt))
    return LatticeMapping(phyLatt,auxLatt,intersect(aux_nnpairs, phy_nnpairs),setdiff(aux_nnpairs,phy_nnpairs))

end

function PeriKagomeMapping(phyLatt::AbstractLattice)
    auxLatt = PeriSqua((2 .* size(phyLatt))...,_Kagome_index(phyLatt))
    aux_nnpairs = _fullize(ineighbor(auxLatt))
    phy_nnpairs = _fullize(ineighbor(phyLatt))
    return LatticeMapping(phyLatt,auxLatt,intersect(aux_nnpairs, phy_nnpairs),setdiff(aux_nnpairs,phy_nnpairs))

end

function PeriSquaMapping(phyLatt::AbstractLattice)
    return LatticeMapping(phyLatt,phyLatt,_fullize(ineighbor(phyLatt)),[])
end

```

---

## File: codes/src/lattice/operations.jl
```julia
function neighbor(Latt::AbstractLattice;level::Int64 = 1,ordered::Bool = false,issort::Bool = true)
    return collect(map(x -> Tuple(issort ? sort(collect(Latt.sitemap[x])) : collect(Latt.sitemap[x])), eachcol(build_neighbor_table(Latt.bond[(ordered,level)], Latt.unitcell, Latt.lattice))))
end
function neighbor(Latt::AbstractLattice,i::Int64;level::Int64 = 1,ordered::Bool = false,issort::Bool = true)
    nb = neighbor(Latt;level = level,ordered = ordered,issort = issort)
    return neighbor(nb,i)
end
neighbor(nb::Vector,i::Int64) = filter(x -> i in x,nb)
neighbor_pbc(nb::Vector,i::Int64) = filter(x -> i in x[1],nb)

function neighborsites(Latt::AbstractLattice,i::Int64;level::Int64 = 1)
    return map(x -> x[1] == i ? x[2] : x[1], neighbor(Latt,i;level = level,ordered = false,issort = true))
end
"""
translation vector on lattice basis
"""
function displacement(Latt::AbstractLattice,i::Int64,j::Int64)
    return collect(sites_to_displacement(i,j,Latt.unitcell,Latt.lattice))
end
"""
translation vector in Descartes coordinate
"""
function distance(Latt::AbstractLattice,i::Int64,j::Int64)
    return collect(displacement_to_vec(displacement(Latt,Latt.asitemap[i],Latt.asitemap[j]),1,1,Latt.unitcell))
end
"""
position on lattice basis with sublattice index
"""
function location(Latt::AbstractLattice,i::Int64)
    return site_to_loc(Latt.asitemap[i],Latt.unitcell,Latt.lattice)
end
"""
position in Descartes coordinate
"""
function coordinate(Latt::AbstractLattice,i::Int64,v::Vector = [0,0])
    return loc_to_pos(Latt[i][2],Latt[i][1],Latt.unitcell) + Latt.unitcell.lattice_vecs * (size(Latt) .* v)
end
# """
#     coordinate(Latt::AbstractLattice, i::Int)

# 获取第 i 个格点的物理坐标 [x, y]。
# 索引顺序假设：基底索引(Basis) -> 宽度方向(W) -> 长度方向(L)
# """
# function coordinate(Latt::AbstractLattice, i::Int)
#     # 1. 获取基本参数
#     # Latt.lattice.L = [W, L]
#     W = Latt.lattice.L[1] 
    
#     a1 = Latt.unitcell.lattice_vecs[1]
#     a2 = Latt.unitcell.lattice_vecs[2]
#     basis_vecs = Latt.unitcell.basis_vecs
    
#     N_basis = length(basis_vecs) # 每个元胞内的格点数 (三角=1, 蜂窝=2)

#     # 2. 索引反解 (Linear Index -> n1, n2, basis_index)
#     # 变成 0-based 索引方便计算
#     idx_0 = i - 1
    
#     # 当前是第几个基底 (1-based)
#     b_idx = (idx_0 % N_basis) + 1
    
#     # 当前是第几个元胞 (0-based)
#     cell_idx = div(idx_0, N_basis)
    
#     # 解析元胞的 grid 坐标 (n1, n2)
#     n1 = cell_idx % W        # 对应 lattice.L[1] 方向
#     n2 = div(cell_idx, W)    # 对应 lattice.L[2] 方向

#     # 3. 计算矢量和
#     # R = n1*a1 + n2*a2 + r_basis
#     coord = n1 .* a1 .+ n2 .* a2 .+ basis_vecs[b_idx]
    
#     return coord
# end
"""
return tb = {L*W*N array}, satisfying tb[i,j,site1] -> site2 which can be obstain by a translation vector [i,j] from site1.
"""
function build_destination_array(Latt::AbstractLattice)
    W,L = Latt.lattice.L
    N = Latt.lattice.N
    tb = zeros(Int64,L,W,N)
    for s in 1:N, i in 1:L,j in 1:W
        tb[i,j,s] = site_to_site(s,[j,i],1,Latt.unitcell,Latt.lattice)
    end
    @assert 0 ∉ tb
    return tb
end
"""
return nbls = {level-th neighbor list}, maps = {array}, satisfying maps[i] = (bond connecting i, sites level-the neighboring i)
"""
function build_neighbor_array(Latt::AbstractLattice;level::Int64 = 1,ordered::Bool = false)
    maps = map_neighbor_table(build_neighbor_table(Latt.bond[(ordered,level)],Latt.unitcell,Latt.lattice))
    maps = [maps[i] for i in 1:Latt.lattice.N]
    nbls = neighbor(Latt;level = level,ordered = ordered)
    return nbls,maps
end
"""
return tb = {L*W*length(states) array}, satisfying tb[i,j,state1] -> state2 which can be obstain by a translation vector [i,j] from state1.
"""
function build_translation_array(Latt::AbstractLattice,states::Vector,intr::Int64=2)
    W,L = Latt.lattice.L
    N = Latt.lattice.N
    dntb = build_destination_array(Latt)
    tb = zeros(Int64,L,W,length(states))
    for i in 1:L, j in 1:W 
        perm = dntb[i,j,:]
        for (is,s) in enumerate(states)
            tb[i,j,is] = statepermute(s,perm,N,intr)
        end
    end
    return tb
end
"""
return tb = {Dict}, satisfying:
- tb[(i,)] -> vector which leads i again, i.e., the smallest periodicity; 
- tb[(i,j)] -> vector which leads j , i.e., the translation vector.
"""
function build_translation_vec_map(Latt::AbstractLattice,states::Vector,intr::Int64=2)
    W,L = Latt.lattice.L
    N = Latt.lattice.N
    dntb = build_destination_array(Latt)
    tb = Dict()
    for i in 1:L, j in 1:W
        perm = dntb[i,j,:]
        for s1 in states
            s2 = statepermute(s1,perm,N,intr)
            if s1 == s2
                exi = get(tb,(s1,),nothing)
                tb[(s1,)] = isnothing(exi) ? [i,j] : (sum(exi) < i+j ? exi : [i,j])
            else
                tb[Tuple(sort([s1,s2]))] = [i,j]
            end
        end
    end
    return tb
end

function _build_neighbor_table(bond::Bond{D}, unit_cell::UnitCell{D}, lattice::Lattice{D}) where {D}

    (; N) = lattice
    (; displacement, orbitals) = bond

    # initialize empty neighbor table
    neighbor_table = []

    # iterate over all unit cells
    for u in 1:N
        # get initial site
        s = loc_to_site(u, orbitals[1], unit_cell)
        # get final site
        s′,pbcv = _site_to_site(s, displacement, orbitals[2], unit_cell, lattice)
        # check if final site was found
        if s′ != 0
            # add to neighbor table
            push!(neighbor_table, ([s,s′],pbcv))
        end
    end

    # if isempty(neighbor_table)
    #     return zeros(Int, 2, 0)
    # else
    #     return hcat(neighbor_table...)
    # end
    return neighbor_table
end


function _site_to_site(s::Int, Δl, o::Int, unit_cell::UnitCell{D}, lattice::Lattice{D}) where {D}

    l = lattice.lvec

    # get unit cell location containing s₁
    o′ = site_to_loc!(l, s, unit_cell, lattice)

    # displace unit cell location
    @. l += Δl
    l₀ = deepcopy(l)

    # apply periodic boundary conditions
    pbc!(l, lattice)

    # get final site
    s′ = loc_to_site(l, o, unit_cell, lattice)

    return s′,collect(l₀ - l)
end

function _build_neighbor_table(bonds, unit_cell::UnitCell{D}, lattice::Lattice{D}) where {D}

    neighbor_tables = []
    for i in eachindex(bonds)
        neighbor_table = _build_neighbor_table(bonds[i], unit_cell, lattice)
        push!(neighbor_tables, neighbor_table...)
    end

    return neighbor_tables
end
"""
((i,j),v), v: i -> j lattice vector, real R = coord(j-i) + basis*v
"""
function neighbor_pbc(Latt::AbstractLattice;level::Int64 = 1,ordered::Bool = false, issort::Bool = false)
    nb = _build_neighbor_table(Latt.bond[(ordered,level)],Latt.unitcell,Latt.lattice)
    if issort
        nb =  map(x -> (Tuple(sort(collect(x[1]))),x[2]), nb)
    end
    return map(x -> (Tuple(Latt.sitemap[x[1]]),x[2]), nb)
end

function neighbor_pbc(Latt::AbstractLattice,i::Int64;level::Int64 = 1,ordered::Bool = false,issort::Bool = false)
    nb = neighbor_pbc(Latt;level = level,ordered = ordered,issort = issort)
    return neighbor_pbc(nb,i)
end

# function neighborsites_pbc(Latt::AbstractLattice,i::Int64;level::Int64 = 1)
#     return map(x -> (x[1][1] == i ? x[1][2] : x[1][1],x[2]), neighbor_pbc(Latt,i;level = level,ordered = false,issort = false))
# end
function neighborsites_pbc(Latt::AbstractLattice;level::Int64 = 1,banlist::Vector = [])
    nbsites = [[] for i in 1:length(Latt)]
    nbpairs = neighbor_pbc(Latt;level = level, issort = false, ordered = false)
    for ((i,j),v) in nbpairs
        v = collect(Int.( v ./ size(Latt)))
        ((i,[0,0]),(j,v)) ∈ banlist && continue
        ((j,[0,0]),(i,-v)) ∈ banlist && continue
        push!(nbsites[i], (j,v))
        push!(nbsites[j], (i,-v))
    end
    return nbsites
end

function ineighbor(Latt::AbstractLattice;level::Int64 = 1,ordered::Bool = false)
    nbs = Tuple[]
    for ((i,j),v) in neighbor_pbc(Latt;level = level, issort = false, ordered = ordered)
        v = collect(Int.( v ./ size(Latt)))
        push!(nbs,((i,[0,0]), (j,v)))
    end
    return nbs
end

```

---

## File: codes/src/lattice/geometry.jl
```julia

# example:
# - triangular
#     RBASIS3 = [(sqrt(3)/2,1/2,0.),(sqrt(3)/2,-1/2,0.),(0.,0.,1.)]
#     KBASIS2 = kbasis2(RBASIS3)
#     FBZpoint = [(1/6,1/3),(1/3,1/6),(1/6,-1/6),(-1/6,-1/3),(-1/3,-1/6),(-1/6,1/6)]
# - square
#     RBASIS3 = [(1.,0.,0.),(0.,1.,0.),(0.,0.,1.)]
#     KBASIS2 = kbasis2(RBASIS3)
#     FBZpoint = [(1/2,1/2),(1/2,-1/2),(-1/2,-1/2),(-1/2,1/2)]

coordinate(a::Union{Matrix,Vector};basis = KBASIS2) = basism(basis)*a

function kbasis3(basis::Vector)
    basis = collect.(basis)
    V = dot(basis[1],cross(basis[2],basis[3]))
    b1 = cross(basis[1],basis[2])*2*pi/V
    b2 = cross(basis[2],basis[3])*2*pi/V
    b3 = cross(basis[3],basis[1])*2*pi/V
    # return Tuple.([b1,b2,b3])
    return [b1,b2,b3]
end

function kbasis2(basis::Vector)
    kbasis = kbasis3(basis)
    kbasis2 = []
    for kvec in kbasis
        kvec[1] != kvec[2] && push!(kbasis2,kvec[1:2])
    end
    return kbasis2
end

basism(basis::Vector) = hcat(collect.(basis)...)

function isinside(target::Vector,boundary::Matrix;isboundary::Bool = false,tol::Float64 = 1e-8)
    boundaryc = collect.(eachcol(boundary))
    map(x -> push!(x,0),boundaryc)
    targetc = vcat(target,0)
    judge = Vector{Bool}(undef,length(boundaryc))
    judge[end] = true
    std = cross(targetc .- boundaryc[end],boundaryc[1] .- boundaryc[end])[3]
    checkfunc(x,y) = isboundary ? >=(x,y) : >(x,y)
    for i in 1:length(boundaryc)-1
        judge[i] = checkfunc(cross(targetc .- boundaryc[i],boundaryc[i+1] .- boundaryc[i])[3] * std, -tol)
    end
    return sum(judge) == length(boundaryc)
end

isinside(target::Vector,boundary::Vector;basis = KBASIS2,kwargs...) = isinside(target,coordinate(hcat(collect.(boundary)...);basis = basis);kwargs...)
isinside(target::Tuple,boundary::Vector;basis = KBASIS2,kwargs...) = isinside(collect(target),boundary;kwargs...)


v2m(lsv::Vector) = hcat(collect.(lsv)...)

function vrange(lsv::Vector,N::Int64)
    Ls = [norm(lsv[i+1] .- lsv[i]) for i in 1:length(lsv)-1]
    Ns = Int.(round.(N*Ls/sum(Ls);digits=0))
    rnode = vcat(0,[sum(Ls[1:i]) for i in eachindex(Ls)])
    vpath = []
    rpath = []

    for (i,n) in enumerate(Ns)
        ts = range(0,1,n)
        push!(vpath,[lsv[i] + t*(lsv[i+1].-lsv[i]) for t in ts]...)
        push!(rpath,sum(Ls[1:i-1]) .+ ts*Ls[i]...)
    end
    return vpath,rpath,rnode
end
function orientate3(a::Vector,basis = [[0.,-1.],[-sqrt(3)/2,1/2],[sqrt(3)/2,1/2]])
    A = map(x -> dot(a,x),basis)
    return findfirst(x -> x == maximum(A),A),maximum(A)
end
```

---

## File: codes/src/lattice/lattice.jl
```julia
using CairoMakie,LatticeUtilities

include("abstract type.jl")
# include("square.jl")
include("simple lattice.jl")
include("composite lattice.jl")
include("operations.jl")
include("plot.jl")
include("geometry.jl")
include("tools.jl")



```

---

## File: codes/src/lattice/tools.jl
```julia
function generate_bonds(fwd_offsets, basis_idxs=(1,1))
    # basis_idxs: (from, to)
    # 如果 from != to (如 Honeycomb A->B)，则无须生成反向，全向=前向
    if basis_idxs[1] != basis_idxs[2]
        bonds = [Bond(basis_idxs, os) for os in fwd_offsets]
        return bonds, bonds
    else
        # 同一基底，需要生成反向以获得几何上的“所有邻居”
        all_offsets = vcat(fwd_offsets, [-1 .* os for os in fwd_offsets])
        fwd_bonds = [Bond(basis_idxs, os) for os in fwd_offsets]
        all_bonds = [Bond(basis_idxs, os) for os in all_offsets]
        return all_bonds, fwd_bonds
    end
end

function getxyzbonds(Latt::AbstractLattice;tol::Float64 = 1e-8,
    direction::Vector = [[sqrt(3)/2,1/2],[sqrt(3)/2,-1/2],[0,1]])
    nbs = ineighbor(Latt)
    return map(direction) do v
        filter(x -> abs(dot(coordinate(Latt,x[1]...) - coordinate(Latt,x[2]...),v)) < tol ,nbs)
    end
end


function build_direction_table(Latt::AbstractLattice)
    nbs = neighborsites_pbc(Latt)
    nd2n = Dict{Tuple,Tuple}()
    nn2d = Dict{Tuple,AbstractDirection}()
    for n in [(i,[0,0]) for i in 1:length(Latt)],nn in nbs[n[1]]
        d = _direction(coordinate(Latt,nn...) - coordinate(Latt,n...))
        nd2n[(n,d)] = nn
        nn2d[(n,nn)] = d
        nn2d[(nn,n)] = d'
    end
    return nd2n,nn2d
end

function _nn_reverse(a::Tuple)
    return ((a[2][1],[0,0]),(a[1][1],-a[2][2]))
end

# function Base.length(lat::SimpleLattice)
#     N_cells = prod(lat.lattice.L)             # W * L
#     N_basis = length(lat.unitcell.basis_vecs) # 基底数量 (Tri=1, Honey=2)
#     return N_cells * N_basis
# end

reverse_map(sitemap::Tuple) = Tuple([findfirst(x -> x == i,sitemap) for i in Tuple(1:length(sitemap))])

# function group(Latt::AbstractLattice, level0::Vector, level::Int64 = maximum(level0) + 1)
#     nbsites = vcat([neighbor(Latt,1;level = i) for i in level0]...)
#     initialsites = unique(vcat(collect.(nbsites)...))
#     groupsites = Vector[]
#     totalsites = Int64[]
#     to = TimerOutput()
#     for site in initialsites
#         site in totalsites && continue
#         l = 1
#         sublattsites = [site,]
#         while l ≤ length(sublattsites)
#             @timeit to "neighbor" nsites = neighborsites(Latt,sublattsites[l];level = level)
#             @timeit to "filter" push!(sublattsites, filter(x -> x ∉ sublattsites, nsites)...)
#             l += 1
#         end
#         @timeit to "sort" sort!(sublattsites)
#         push!(groupsites, sublattsites)
#         push!(totalsites, sublattsites...)
#     end
#     @assert isequal(1:length(Latt),sort(totalsites))
#     @assert length(groupsites) ≠ 1 "group failed, change the lattice size"
#     show(to)
#     return groupsites
# end

# function group(Latt::AbstractLattice, level0::Vector, level::Int64 = maximum(level0) < 3 ? maximum(level0) + 1 : maximum(level0) + 2)
#     nbsites = vcat([neighbor(Latt,1;level = i) for i in level0]...)
#     initialsites = unique(vcat(collect.(nbsites)...))
#     groupsites = Vector[]
#     totalsites = Int64[]
#     # to = TimerOutput()

#     # @timeit to "neighbor" begin 
#         nb = neighbor(Latt;level = level)
#         nbsites = [Int64[] for _ in 1:length(Latt)]
#         for (i,j) in nb 
#             push!(nbsites[i],j)
#             push!(nbsites[j],i)
#         end
#         nbsites = Tuple.(Tuple.(nbsites))
#     # end
    
#     for site in initialsites
#         site in totalsites && continue
#         l = 1
#         sublattsites = [site,]
#         while l ≤ length(sublattsites)
#             # @timeit to "neighbor" nsites = neighborsites(Latt,sublattsites[l];level = level)
#             # @timeit to "filter" 
#             push!(sublattsites, filter(x -> x ∉ sublattsites, nbsites[sublattsites[l]])...)
#             l += 1
#         end
#         # @timeit to "sort" 
#         sort!(sublattsites)
#         push!(groupsites, sublattsites)
#         push!(totalsites, sublattsites...)
#     end
#     @assert isequal(1:length(Latt),sort(totalsites))
#     @assert length(groupsites) ≠ 1 "group failed, change the lattice size"
#     # show(to)
#     return groupsites
# end

# function FCM(data::Matrix, centers::Matrix, m=2.0)
#     n_samples = size(data, 2)
#     n_clusters = size(centers, 2)
#     weights = zeros(n_clusters, n_samples)
    
#     for i in 1:n_samples
#         x = data[:, i]
#         dists = [norm(x - centers[:, c]) for c in 1:n_clusters]
        
#         # FCM 隶属度公式
#         for c in 1:n_clusters
#             # 避免除以 0
#             if dists[c] < 1e-10
#                 weights[:, i] .= 0.0
#                 weights[c, i] = 1.0
#                 break
#             end
            
#             sum_denom = sum((dists[c] / dists[j])^(2/(m-1)) for j in 1:n_clusters)
#             weights[c, i] = 1.0 / sum_denom
#         end
#     end
#     return weights
# end

# function _magnetic_cell_size(q_frac::Vector{Rational{Int}})
#     # 1. 搜集所有满足相位条件的候选向量
#     candidates = Vector{Int}[]
#     search_range = 5:-1:-5 # 范围通常不需要太大，除非 Q 分母极大
    
#     for u1 in search_range, u2 in search_range
#         if u1 == 0 && u2 == 0; continue; end
        
#         # 检查相位条件: Q . R = 2 * pi * integer
#         # 即 h1*u1 + h2*u2 = integer
#         phase = q_frac[1] * u1 + q_frac[2] * u2
#         if isinteger(phase)
#             push!(candidates, [u1, u2])
#         end
#     end
    
#     # 2. 核心优化：先按向量长度排序
#     # 这样我们在后面循环时，总是先尝试短向量
#     sort!(candidates, by = v -> v[1]^2 + v[2]^2)
    
#     min_vol = Inf
#     min_len_sum = Inf
#     best_vectors = ([], [])
    
#     # 3. 寻找线性无关对
#     for i in 1:length(candidates)
#         for j in (i+1):length(candidates)
#             v1 = candidates[i]
#             v2 = candidates[j]
            
#             # 计算体积 (行列式绝对值)
#             vol = abs(v1[1]*v2[2] - v1[2]*v2[1])
            
#             # 跳过共线向量 (vol=0)
#             if vol == 0; continue; end
            
#             # 计算两向量长度平方和，作为次级判据
#             len_sum = (v1[1]^2 + v1[2]^2) + (v2[1]^2 + v2[2]^2)
            
#             # 更新逻辑：
#             # 1. 找到更小的体积 -> 必须更新
#             # 2. 体积相同，但找到了更短的向量 -> 也要更新
#             if vol < min_vol
#                 min_vol = vol
#                 min_len_sum = len_sum
#                 best_vectors = (v1, v2)
#             elseif vol == min_vol && len_sum < min_len_sum
#                 min_len_sum = len_sum
#                 best_vectors = (v1, v2)
#             end
#         end
#     end
    
#     return Int(min_vol), best_vectors
# end

kbasis2(Latt::AbstractLattice) = collect.(eachcol(Latt.unitcell.reciprocal_vecs))
# rbasis2(Latt::AbstractLattice) = collect.(eachcol(vcat(Latt.unitcell.lattice_vecs)))
# rbasis3(Latt::AbstractLattice) = collect.(eachcol(vcat(Latt.unitcell.lattice_vecs,zeros(2)')))
function hoppingvector(Latt::AbstractLattice,i::Int64,j::Int64,v::Vector)
    return coordinate(Latt,j) - coordinate(Latt,i) + Latt.unitcell.lattice_vecs * (size(Latt) .* v)
end

displacement(Latt::AbstractLattice,i::Tuple,j::Tuple) = coordinate(Latt,j...) - coordinate(Latt,j...)

```

---

## File: codes/src/lattice/simple lattice.jl
```julia

mutable struct SimpleLattice{D,S,L} <: AbstractLattice
    unitcell::LatticeUtilities.UnitCell
    lattice::LatticeUtilities.Lattice
    bond::Dict
    sitemap::Tuple
    asitemap::Tuple
    group::Union{Nothing,Tuple}
    function SimpleLattice(unitcell::UnitCell,lattice::Lattice{D},bond::Dict,sitemap::Tuple = Tuple(1:*(lattice.L...))) where D
        @assert unitcell.n == 1
        S = lattice.L
        asitemap = reverse_map(sitemap)
        return new{D,S,*(S...)}(unitcell,lattice,bond,sitemap,asitemap,nothing)
    end
end

Base.length(::SimpleLattice{D,S,L}) where {D,S,L} = L

function PeriSqua(L::Int64, W::Int64, sitemap::Tuple = Tuple(1:L*W))
    # 定义正方晶格元胞
    sq = UnitCell(lattice_vecs = [[1., 0.], [0., 1.]], basis_vecs = [[0., 0.]])
    lattice = Lattice(L = [L, W], periodic = [true, true])

    # --- 定义前向偏移量 (Forward Offsets) ---
    
    # 1NN (d^2 = 1): (1,0), (0,1)
    os_1 = [[1, 0], [0, 1]]
    
    # 2NN (d^2 = 2): (1,1), (1,-1) [对角线]
    os_2 = [[1, 1], [1, -1]]
    
    # 3NN (d^2 = 4): (2,0), (0,2) [沿轴跳一步]
    os_3 = [[2, 0], [0, 2]]
    
    # 4NN (d^2 = 5): (2,1), (1,2), (2,-1), (1,-2) [马步]
    os_4 = [[2, 1], [1, 2], [2, -1], [1, -2]]
    
    # 5NN (d^2 = 8): (2,2), (2,-2) [对角跳一步]
    os_5 = [[2, 2], [2, -2]]
    
    # 6NN (d^2 = 9): (3,0), (0,3) [沿轴跳两步]
    os_6 = [[3, 0], [0, 3]]

    # --- 生成 Bond ---
    b1_all, b1_fwd = generate_bonds(os_1)
    b2_all, b2_fwd = generate_bonds(os_2)
    b3_all, b3_fwd = generate_bonds(os_3)
    b4_all, b4_fwd = generate_bonds(os_4)
    b5_all, b5_fwd = generate_bonds(os_5)
    b6_all, b6_fwd = generate_bonds(os_6)

    bond = Dict(
        # Order 1
        (true, 1) => b1_all, (false, 1) => b1_fwd,
        # Order 2
        (true, 2) => b2_all, (false, 2) => b2_fwd,
        # Order 3
        (true, 3) => b3_all, (false, 3) => b3_fwd,
        # Order 4
        (true, 4) => b4_all, (false, 4) => b4_fwd,
        # Order 5
        (true, 5) => b5_all, (false, 5) => b5_fwd,
        # Order 6
        (true, 6) => b6_all, (false, 6) => b6_fwd,
    )

    return SimpleLattice(sq, lattice, bond, sitemap)
end

function XCPeriTria(L::Int64, W::Int64, sitemap::Tuple = Tuple(1:L*W))
    tria = UnitCell(lattice_vecs = [[1., 0.], [0.5, sqrt(3)/2]], basis_vecs = [[0., 0.]])
    lattice = Lattice(L = [L, W], periodic = [true, true])

# --- 偏移量定义 ---
    
    # Order 1 (d^2=1): 6 neighbors
    os_1 = [[1, 0], [0, 1], [-1, 1]]
    
    # Order 2 (d^2=3): 6 neighbors
    os_2 = [[1, 1], [1, -2], [2, -1]]
    
    # Order 3 (d^2=4): 6 neighbors (2 * os_1)
    os_3 = [[2, 0], [0, 2], [-2, 2]]
    
    # Order 4 (d^2=7): 12 neighbors -> 6 forward offsets
    # 类似正方晶格的"马步"，但在三角晶格中方向更多
    os_4 = [[2, 1], [1, 2], [3, -1], [3, -2], [1, -3], [2, -3]]
    
    # Order 5 (d^2=9): 6 neighbors (3 * os_1)
    os_5 = [[3, 0], [0, 3], [-3, 3]]
    
    # Order 6 (d^2=12): 6 neighbors (2 * os_2)
    os_6 = [[2, 2], [2, -4], [4, -2]]

    # --- 生成 Bonds ---
    b1_all, b1_fwd = generate_bonds(os_1)
    b2_all, b2_fwd = generate_bonds(os_2)
    b3_all, b3_fwd = generate_bonds(os_3)
    b4_all, b4_fwd = generate_bonds(os_4)
    b5_all, b5_fwd = generate_bonds(os_5)
    b6_all, b6_fwd = generate_bonds(os_6)

    bond = Dict(
        (true, 1) => b1_all, (false, 1) => b1_fwd,
        (true, 2) => b2_all, (false, 2) => b2_fwd,
        (true, 3) => b3_all, (false, 3) => b3_fwd,
        (true, 4) => b4_all, (false, 4) => b4_fwd,
        (true, 5) => b5_all, (false, 5) => b5_fwd,
        (true, 6) => b6_all, (false, 6) => b6_fwd,
    )

    return SimpleLattice(tria, lattice, bond, sitemap)
end

```

---

## File: codes/src/lattice/tree.jl
```julia
using AbstractTrees

abstract type AbstractTreeNode end
abstract type AbstractObservableTreeNode <: AbstractTreeNode end
# abstract type  <: AbstractTreeNode end

mutable struct LatticeTreeNode <: AbstractTreeNode
    A::Union{Nothing,Tuple}
    parent::Union{Nothing,LatticeTreeNode}
    children::Vector{LatticeTreeNode}

    function LatticeTreeNode(
        A::Union{Nothing,Tuple},
        parent::LatticeTreeNode,
        children::Vector{LatticeTreeNode}=LatticeTreeNode[],
    )
        return new(A,parent,children)
    end

    function LatticeTreeNode(
        A::Union{Nothing,Tuple},
        children::Vector{LatticeTreeNode}=LatticeTreeNode[],
    )
    return new(A,nothing,children)
    end

    # LatticeTreeNode() = LatticeTreeNode()
    # LatticeTreeNode(A::AbstractTensorMap) = LatticeTreeNode(IdentityOperator(A,0))
end

AbstractTrees.nodevalue(node::AbstractTreeNode) = node.A
AbstractTrees.parent(node::AbstractTreeNode) = node.parent
AbstractTrees.children(node::AbstractTreeNode) = node.children
AbstractTrees.ParentLinks(::Type{AbstractTreeNode}) = StoredParents()
AbstractTrees.ChildIndexing(::Type{AbstractTreeNode}) = IndexedChildren()
AbstractTrees.NodeType(::Type{AbstractTreeNode}) = HasNodeType()
AbstractTrees.nodetype(::T) where T <: AbstractTreeNode = T

function addchild!(node::AbstractTreeNode, child::AbstractTreeNode)
    isnothing(child.parent) ? child.parent = node : @assert child.parent == node
    push!(node.children, child)
    return nothing
end

function addchild!(node::T, A::Tuple) where T <: AbstractTreeNode
    addchild!(node,T(A))
    return nothing
end

function cutparent!(node::AbstractTreeNode)
    node.parent = nothing
    return node
end


function Base.show(io::IO, Root::AbstractTreeNode)
    print_tree(Root;maxdepth = 16)
    return nothing
end

isinside(A::Tuple{Int64, Vector{Int64}}, root::LatticeTreeNode) = A  ∈ map(x -> x.A,PreOrderDFS(root))

function findpath(Latt::AbstractLattice, initial::Tuple, target::Tuple, banlist::Vector = [], N::Int64 = 5)
    root = LatticeTreeNode(initial)
    buildtree!(root,neighborsites_pbc(Latt;banlist = banlist),initial,target,N)
    path = Vector[]
    for l in Leaves(root)
        if l.A == target
            tmppath = Tuple[]
            while !isnothing(l)
                push!(tmppath,l.A)
                l = l.parent
            end
            push!(path,tmppath)
        end
    end
    return Tuple.(path)
end

function buildtree!(root::LatticeTreeNode, nbsites::Vector, initial::Tuple, target::Tuple, N::Int64 = 5)
    totalsites = [initial,]

    leaves = collect(Leaves(root))
    while target ∉ map(x -> x.A, leaves)
        childrens = LatticeTreeNode[]
        childrensites = Tuple[]
        for l in leaves
            i,v = l.A
            for (inbs,nbs) in enumerate(map(x -> (x[1],x[2] + v),nbsites[i]))
                nbs in totalsites && continue 
                addchild!(l,nbs)
                push!(childrensites,nbs)
            end
            push!(childrens, l.children...)
        end
        push!(totalsites,childrensites...)
        leaves = childrens
    end
    return root
end


function findpath(Latt::AbstractLattice, initial::Tuple, targets::Vector, banlist::Vector = [], N::Int64 = 5)
    root = LatticeTreeNode(initial)
    leaves = collect(Leaves(root))
    totalsites = [initial,]
    nbsites = neighborsites_pbc(Latt;banlist = banlist)
    tgs = deepcopy(targets)
    while !isempty(tgs)
        childrens = LatticeTreeNode[]
        childrensites = Tuple[]
        for l in leaves
            i,v = l.A
            for (inbs,nbs) in enumerate(map(x -> (x[1],x[2] + v),nbsites[i]))
                nbs in totalsites && continue 
                addchild!(l,nbs)
                push!(childrensites,nbs)
            end
            push!(childrens, l.children...)
        end
        push!(totalsites,childrensites...)
        leaves = childrens
        setdiff!(tgs,map(x -> x.A,leaves))
    end
    paths = [Tuple[] for _ in eachindex(targets)]
    for l in PreOrderDFS(root)
        id = findfirst(x -> x == l.A, targets)
        isnothing(id) && continue
        tmppath = Tuple[]
        while !isnothing(l)
            push!(tmppath,l.A)
            l = l.parent
        end
        push!(paths[id], Tuple(tmppath))
    end

    return paths
end

```

---

## File: codes/src/lattice/methods.jl
```julia
# abstract type SimpleLattice{D,S,L} <: AbstractLattice end

Base.@propagate_inbounds Base.getindex(A::AbstractLattice, i::Int) = reverse(location(A,i))
Base.size(A::AbstractLattice) = A.lattice.L
TensorKit.dim(A::AbstractLattice) = dim(A.lattice)
TensorKit.dim(::Lattice{D}) where D = D
# Base.@propagate_inbounds Base.setindex!(A::SimpleLattice, value, i::Int) = 1




```

---

## File: codes/src/lattice/composite lattice.jl
```julia

mutable struct CompositeLattice{D,S,L} <: AbstractLattice
    unitcell::LatticeUtilities.UnitCell
    lattice::LatticeUtilities.Lattice
    bond::Dict
    sitemap::Tuple
    asitemap::Tuple
    group::Union{Nothing,Tuple}
    function CompositeLattice(unitcell::UnitCell,lattice::Lattice{D},bond::Dict,sitemap::Tuple = Tuple(1:*(lattice.L...) * unitcell.n)) where D
        asitemap = Tuple([findfirst(x -> x == i,sitemap) for i in Tuple(1:*(lattice.L...) * unitcell.n)])
        return new{D,lattice.L,*(lattice.L...) * unitcell.n}(unitcell,lattice,bond,sitemap,asitemap,nothing)
    end
end

Base.length(::CompositeLattice{D,S,L}) where {D,S,L} = L

function XCPeriHoneycomb(L::Int64, W::Int64, sitemap::Tuple = Tuple(1:2L*W))
honey = UnitCell(
        lattice_vecs = [[1., 0.], [0.5, sqrt(3)/2]],
        basis_vecs   = [[0., 0.], [0.5, sqrt(3)/6]] 
    )
    lattice = Lattice(L = [L, W], periodic = [true, true])

    # --- 辅助变量 ---
    # 三角晶格前向 (用于同子格 A-A 连接)
    tri_fwd_1 = [[1, 0], [0, 1], [-1, 1]]           # d^2=1
    tri_fwd_2 = [[1, 1], [1, -2], [2, -1]]          # d^2=3

    # --- 偏移量定义 ---

    # Order 1 (A->B, d^2=1/3): 3 neighbors
    os_1 = [[0, 0], [-1, 0], [0, -1]]

    # Order 2 (A->A / B->B, d^2=1): 6 neighbors
    # 使用 tri_fwd_1

    # Order 3 (A->B, d^2=4/3): 3 neighbors
    os_3 = [[1, -1], [-1, 1], [-1, -1]]

    # Order 4 (A->B, d^2=7/3): 6 neighbors
    os_4 = [[1, 0], [0, 1], [-2, 1], [-1, 2], [1, -2], [2, -1]]

    # Order 5 (A->A / B->B, d^2=3): 6 neighbors
    # 使用 tri_fwd_2

    # Order 6 (A->B, d^2=13/3): 3 neighbors
    # 几何上对应 3NN 的更远延伸
    os_6 = [[2, -2], [-2, 2], [-2, -2]]

    # --- 生成 Bonds ---
    
    # A->B 类型 (Order 1, 3, 4, 6)
    b1_all, _ = generate_bonds(os_1, (1, 2))
    b3_all, _ = generate_bonds(os_3, (1, 2))
    b4_all, _ = generate_bonds(os_4, (1, 2))
    b6_all, _ = generate_bonds(os_6, (1, 2))

    # A->A / B->B 类型 (Order 2, 5)
    # 2NN
    b2a_all, b2a_fwd = generate_bonds(tri_fwd_1, (1, 1))
    b2b_all, b2b_fwd = generate_bonds(tri_fwd_1, (2, 2))
    b2_all = vcat(b2a_all, b2b_all)
    b2_fwd = vcat(b2a_fwd, b2b_fwd)
    
    # 5NN
    b5a_all, b5a_fwd = generate_bonds(tri_fwd_2, (1, 1))
    b5b_all, b5b_fwd = generate_bonds(tri_fwd_2, (2, 2))
    b5_all = vcat(b5a_all, b5b_all)
    b5_fwd = vcat(b5a_fwd, b5b_fwd)

    bond = Dict(
        # Order 1 (AB)
        (true, 1) => b1_all, (false, 1) => b1_all,
        # Order 2 (AA/BB)
        (true, 2) => b2_all, (false, 2) => b2_fwd,
        # Order 3 (AB)
        (true, 3) => b3_all, (false, 3) => b3_all,
        # Order 4 (AB)
        (true, 4) => b4_all, (false, 4) => b4_all,
        # Order 5 (AA/BB)
        (true, 5) => b5_all, (false, 5) => b5_fwd,
        # Order 6 (AB)
        (true, 6) => b6_all, (false, 6) => b6_all,
    )
    
    return CompositeLattice(honey, lattice, bond, sitemap)
end

function ZZPeriHoneycomb(L::Int64, W::Int64, sitemap::Tuple = Tuple(1:4*L*W))
    # --- 1. Define Unit Cell (Horizontal Bonds / Zigzag along Y) ---
    # Bond length a = 1.0
    # Lattice vectors for 4-site rectangular cell
    lx = 3.0
    ly = sqrt(3)
    
    # Basis vectors (4 sites)
    # 1: (0,0) A
    # 2: (1,0) B (Horizontal bond)
    # 3: (1.5, √3/2) A
    # 4: (2.5, √3/2) B
    b1 = [0.0, 0.0]
    b2 = [0.5, sqrt(3)/2]
    b3 = [1.5, sqrt(3)/2]
    b4 = [2.0, 0.0]
    
    unitcell = UnitCell(
        lattice_vecs = [[lx, 0.0], [0.0, ly]],
        basis_vecs   = [b1, b2, b3, b4]
    )
    
    lattice = Lattice(L = [L, W], periodic = [true, true])

    # --- 2. Generate Bonds by Distance Search ---
    # Target distances (squared) for bond length a=1
    # 1NN: d=1 => d^2=1
    # 2NN: d=√3 => d^2=3
    # 3NN: d=2 => d^2=4
    TOL = 1e-4
    d2_targets = Dict(
        1 => 1.0,
        2 => 3.0,
        3 => 4.0
    )
    
    # Storage for bonds
    bonds_all = Dict(1 => Bond[], 2 => Bond[], 3 => Bond[])
    bonds_fwd = Dict(1 => Bond[], 2 => Bond[], 3 => Bond[])
    
    # Search range (enough to cover 3NN)
    search_range = -2:2
    
    for u in 1:4, v in 1:4
        pos_u = unitcell.basis_vecs[u]
        pos_v = unitcell.basis_vecs[v]
        
        for dx in search_range, dy in search_range
            # Offset vector in real space
            # R = dx * a1 + dy * a2
            rx = dx * lx
            ry = dy * ly
            
            # Vector from u to v'
            diff = (pos_v .+ [rx, ry]) .- pos_u
            dist2 = dot(diff, diff)
            
            # Identify Neighbor Order
            order = 0
            for (o, target) in d2_targets
                if abs(dist2 - target) < TOL
                    order = o
                    break
                end
            end
            
            if order > 0
                bond = Bond((u, v), [dx, dy])
                push!(bonds_all[order], bond)
                
                # Filter for Forward Bonds (for non-redundant storage)
                # Logic: keep if u < v, or if u == v and offset is positive
                is_fwd = false
                if u < v
                    is_fwd = true
                elseif u == v
                    # Lexicographic positive check for self-bonds
                    if dx > 0 || (dx == 0 && dy > 0)
                        is_fwd = true
                    end
                end
                
                if is_fwd
                    push!(bonds_fwd[order], bond)
                end
            end
        end
    end

    # --- 3. Construct Bond Dictionary ---
    bond_dict = Dict(
        (true, 1) => bonds_all[1], (false, 1) => bonds_fwd[1],
        (true, 2) => bonds_all[2], (false, 2) => bonds_fwd[2],
        (true, 3) => bonds_all[3], (false, 3) => bonds_fwd[3]
    )

    return CompositeLattice(unitcell, lattice, bond_dict, sitemap)
end

function PeriKagome(L::Int64, W::Int64, sitemap::Tuple = Tuple(1:3*L*W))
    # --- 1. 定义几何参数 (Bond Length a=1) ---
    # Kagome 晶格可以看作是 Triangular 晶格去掉 1/4 节点，
    # 或者看作 3 原子基底的 Triangular 晶格。
    # 为了让最近邻键长为 1.0:
    # 晶格矢量长度应为 2.0
    
    # 晶格矢量 (夹角 60 度)
    lx = 2.0
    ly = sqrt(3) # 对应 2 * sin(60)
    
    a1 = [2.0, 0.0]
    a2 = [1.0, sqrt(3)]
    
    # 基矢 (3 Sites, 构成一个正三角形)
    # 1: (0,0) - 左下
    # 2: (1,0) - 右下
    # 3: (0.5, √3/2) - 顶部
    b1 = [0.0, 0.0]
    b2 = [1.0, 0.0]
    b3 = [0.5, sqrt(3)/2]
    
    unitcell = UnitCell(
        lattice_vecs = [a1, a2],
        basis_vecs   = [b1, b2, b3]
    )
    
    lattice = Lattice(L = [L, W], periodic = [true, true])

    # --- 2. 自动生成 Bond (基于距离搜索) ---
    # 键长 a = 1
    # 1NN: d = 1          => d^2 = 1.0 (三角形边)
    # 2NN: d = √3 ≈ 1.732 => d^2 = 3.0 (跨越六边形)
    # 3NN: d = 2          => d^2 = 4.0 (直线跨越两个三角形)
    
    TOL = 1e-4
    d2_targets = Dict(
        1 => 1.0,
        2 => 3.0,
        3 => 4.0
    )
    
    # 存储容器
    bonds_all = Dict(1 => Bond[], 2 => Bond[], 3 => Bond[])
    bonds_fwd = Dict(1 => Bond[], 2 => Bond[], 3 => Bond[])
    
    # 搜索范围
    search_range = -2:2
    
    for u in 1:3, v in 1:3
        pos_u = unitcell.basis_vecs[u]
        pos_v = unitcell.basis_vecs[v]
        
        for dx in search_range, dy in search_range
            # 计算实空间偏移
            # R = dx * a1 + dy * a2
            rx = dx * a1[1] + dy * a2[1]
            ry = dx * a1[2] + dy * a2[2]
            
            diff = (pos_v .+ [rx, ry]) .- pos_u
            dist2 = dot(diff, diff)
            
            # 判定近邻阶数
            order = 0
            for (o, target) in d2_targets
                if abs(dist2 - target) < TOL
                    order = o
                    break
                end
            end
            
            if order > 0
                bond = Bond((u, v), [dx, dy])
                push!(bonds_all[order], bond)
                
                # 筛选 Forward Bonds
                is_fwd = false
                if u < v
                    is_fwd = true
                elseif u == v
                    # 对于同子格连接 (例如 3NN 直线跳跃)，使用字典序去重
                    if dx > 0 || (dx == 0 && dy > 0)
                        is_fwd = true
                    end
                end
                
                if is_fwd
                    push!(bonds_fwd[order], bond)
                end
            end
        end
    end

    # --- 3. 构建返回对象 ---
    bond_dict = Dict(
        (true, 1) => bonds_all[1], (false, 1) => bonds_fwd[1],
        (true, 2) => bonds_all[2], (false, 2) => bonds_fwd[2],
        (true, 3) => bonds_all[3], (false, 3) => bonds_fwd[3]
    )

    return CompositeLattice(unitcell, lattice, bond_dict, sitemap)
end
```

---

## File: codes/src/lattice/plot.jl
```julia

function plotLatt!(ax::Axis,Latt::AbstractLattice,
    # xshift::Vector = collect.(eachcol(Latt.unitcell.lattice_vecs))[1],
    # yshift::Vector = collect.(eachcol(Latt.unitcell.lattice_vecs))[2],
    ;kwargs...)

    Lx,Ly = size(Latt)

    bond = get(kwargs, :bond, true)
    tplevel = get(kwargs, :tplevel, (1))
    site = get(kwargs, :site, false)
    selectedsite = get(kwargs,:selectedsite,1:length(Latt))
    sitelabel = get(kwargs, :sitelabel, true)
    sitesize = get(kwargs, :sitesize, 16 .* ones(length(selectedsite)))
    sitecolor = get(kwargs, :sitecolor, [:grey for _ in 1:length(selectedsite)])
    sitealpha = get(kwargs, :sitealpha, ones(length(selectedsite)))
    total_shift = get(kwargs, :total_shift, [0,0])
    
    linewidth = get(kwargs, :linewidth, 2)
    linecolor = get(kwargs, :linecolor, RGBf(0.5, 0.5, 0.5))


    if bond
        for level in tplevel
            # NN bond 
            for ((i, j),v) in get(kwargs,:pairs,neighbor_pbc(Latt;level = level,issort = false,ordered = true))

                    x = map([i, j]) do i
                        coordinate(Latt, i)[1] + total_shift[1]
                    end
                    y = map([i, j]) do i
                        coordinate(Latt, i)[2] + total_shift[2]
                    end

                    x[2] += (Latt.unitcell.lattice_vecs * v)[1]
                    y[2] += (Latt.unitcell.lattice_vecs * v)[2]
                    # x[1] -= v[1] * xshift[1] + v[1] * yshift[1]
                    # y[1] -= v[1] * xshift[2] + v[2] * yshift[2]

                    # if abs((coordinate(Latt,i) .- coordinate(Latt,j))[1]) > (Lx-1)*xshift[1] - 1e-5 
                    #     x[findmin(x)[2]] += xshift[1] * Lx
                    #     y[findmin(y)[2]] += xshift[2] * Lx
                    # end

                    # if abs((coordinate(Latt,i) .- coordinate(Latt,j))[2]) > (Ly-1)*yshift[2] - 1e-5 
                    #     x[findmin(x)[2]] += yshift[1] * Ly
                    #     y[findmin(y)[2]] += yshift[2] * Ly
                    # end

                    lines!(ax, x, y;
                        linewidth=linewidth,
                        color=linecolor,
                    )
            end
        end
    end

    if site
        for (i,s) in enumerate(selectedsite)
                x, y = coordinate(Latt, s)

                CairoMakie.scatter!(ax, x + total_shift[1], y + total_shift[2];
                    markersize=sitesize[i],
                    color=sitecolor[i],
                    alpha = sitealpha[i])
        
                sitelabel && text!(ax, x + 0.05 + total_shift[1], y + 0.05 + total_shift[2]; text = "$s")
        end
    end
    
end


function arrow0!(ax::Axis,x, y, u, v; arrowsize=0.386, color=:black, transparency=1,linewidth = 1.2)
    nuv = sqrt(u^2 + v^2)
    v1, v2 = [u;v] / nuv,  [-v;u] / nuv
    v4 = (3*v1 + v2)/3.1623  # sqrt(10) to get unit vector
    v5 = v4 - 2*(v4'*v2)*v2
    v4, v5 = arrowsize*nuv*v4, arrowsize*nuv*v5
    lines!(ax,[x,x+u], [y,y+v], color=(color,transparency),linewidth = linewidth)
    lines!(ax,[x+u,x+u-v5[1]], [y+v,y+v-v5[2]], color=(color,transparency),linewidth = linewidth)
    lines!(ax,[x+u,x+u-v4[1]], [y+v,y+v-v4[2]], color=(color,transparency),linewidth = linewidth)
end

function arrowc!(ax::Axis,x, y, u, v; kwargs...)
    arrow0!(ax,x-u/2,y-v/2,u,v;kwargs...)
end

function arrow2!(ax::Axis,x, y, u, v; arrowsize=0.386, color=:black, transparency=1,linewidth = 1.2)
    nuv = sqrt(u^2 + v^2)
    v1, v2 = [u;v] / nuv,  [-v;u] / nuv
    v4 = (3*v1 + v2)/3.1623  # sqrt(10) to get unit vector
    v5 = v4 - 2*(v4'*v2)*v2
    v4, v5 = arrowsize*nuv*v4, arrowsize*nuv*v5
    lines!(ax,[x,x+u], [y,y+v], color=(color,transparency),linewidth = linewidth)
    lines!(ax,[x+u,x+u-v5[1]], [y+v,y+v-v5[2]], color=(color,transparency),linewidth = linewidth)
    lines!(ax,[x+u,x+u-v4[1]], [y+v,y+v-v4[2]], color=(color,transparency),linewidth = linewidth)
end

function arrowz!(ax::Axis3,x,y,z, s; arrowsize=0.386, color=:black, transparency=1,linewidth = 1.2)
    u=0
    v=s
    nuv = sqrt(u^2 + v^2)
    v1, v2 = [u;v] / nuv,  [-v;u] / nuv
    v4 = (3*v1 + v2)/3.1623  # sqrt(10) to get unit vector
    v5 = v4 - 2*(v4'*v2)*v2
    v4, v5 = arrowsize*nuv*v4, arrowsize*nuv*v5
    lines!(ax,[x,x],[y,y+u], [z,z+v], color=(color,transparency),linewidth = linewidth)
    lines!(ax,[x,x],[y+u,y+u-v5[1]], [z+v,z+v-v5[2]], color=(color,transparency),linewidth = linewidth)
    lines!(ax,[x,x],[y+u,y+u-v4[1]], [z+v,z+v-v4[2]], color=(color,transparency),linewidth = linewidth)
end

getfigsize(Latt::AbstractLattice,scale::Number = 30) = (height = (size(Latt)[2]+1)*scale*norm(Latt.unitcell.lattice_vecs[2,2]), width = (size(Latt)[1] + 1)*scale*norm(Latt.unitcell.lattice_vecs[1,1]))

function FBZboundary!(ax::Axis,BDpoint::Matrix;
    linewidth::Number = 2.0,
    color::Symbol = :black,
    showbasis::Bool = false,
    arrowsize::Number = 0.2,
    arrowwidth::Number = 2.0,
    arrowcolor::Symbol = :blue,kwargs...
    )
    BDpoint = hcat(BDpoint,BDpoint[:,1])
    boundary!(ax,BDpoint;linewidth = linewidth,color = color,kwargs...)
    if showbasis
        arrow0!(ax,0,0,KBASIS2[1]...;arrowsize = arrowsize,color = arrowcolor,linewidth = arrowwidth)
        arrow0!(ax,0,0,KBASIS2[2]...;arrowsize = arrowsize,color = arrowcolor,linewidth = arrowwidth)
    end

end

function boundary!(ax::Axis,BDpoint::Matrix;kwargs...)
    boundary!(ax,collect(eachcol(BDpoint));kwargs...) 
end

function boundary!(ax::Axis,BDpoint::Vector;basis = KBASIS2,
    shift = [0.,0.],
    linewidth::Number = 2.0,
    color::Symbol = :black,
    breathing = 1,kwargs...)
    coord = [basism(basis)*collect(vec) for vec in BDpoint]
    x = breathing*vcat([coord[ii][1] for ii in eachindex(coord)],coord[1][1]) .+ shift[1]
    y = breathing*vcat([coord[ii][2] for ii in eachindex(coord)],coord[1][2]) .+ shift[2]
    lines!(ax,x,y,linewidth = linewidth,color = color;kwargs...)
end

FBZboundary!(ax::Axis,BDpoint::Vector;kwargs...) = FBZboundary!(ax,hcat(collect.(BDpoint)...);kwargs...)

```

---

## File: codes/src/observable/calObs.jl
```julia

function calObs!(O::Observable, ψ::LGState)
    for (i,o) in O.O1
        O.values[i] = real(_calObs1(ψ,o,i))
    end
    for (((i,vi),(j,vj)),o) in O.O2
        O.values[((i,vi),(j,vj))] = real(_calObs2(ψ,o,i,j,ψ.nn2d[(i,vi),(j,vj)]))
    end
    return O
end

function measure(ψ::LGState,H::Hamiltonian,algo::SimpleUpdate)
    E = 0.0
    for ((sitei,sitej),J) in H.H2
        if haskey(ψ.nn2d,(sitei,sitej))
            E += _calObs2(ψ,J,sitei,sitej)
        else
            # swap int
            paths = H.nnnpath[(sitei,sitej)]
            for path in paths
            # path = paths[1]
                _swap!(ψ,path[1:end-1],algo)
                (j′,vj′),(i′,vi′) = path[end-1:end]
                E += _calObs2(ψ,J,(i′,vi′),(j′,vj′)) / length(paths)
                _swap!(ψ,reverse(path[1:end-1]),algo)
            end
        end
    end
    for (i,h) in H.H1 
        E += _calObs1(ψ,h,i)
    end
    return E
end

measure(ψ::LGState,H::Hamiltonian,trunc::TruncationScheme) = measure(ψ,H,SimpleUpdate(trunc))

function _calObs2(ψ::LGState, Os::Vector, i::Int64, j::Int64, ::RIGHT)
    Γl, λlr, λlu, λld, λll = ψ[i]
    Γr, λrr, λru, λrd, λrl = ψ[j]

    Γl′ = λΓcontract(Γl, sqrt(λlr), λlu, λld, λll)
    Γr′ = λΓcontract(Γr, λrr, λru, λrd, sqrt(λrl))

    _,K,_ = kernalize(Γl′,Γr′,RIGHT())
    return map(O -> real(_inner(action(K,O),K)),Os)
end

function _calObs2(ψ::LGState, Os::Vector, i::Int64, j::Int64, ::UP)
    Γu, λur, λuu, λud, λul = ψ[j]
    Γd, λdr, λdu, λdd, λdl = ψ[i]

    Γu′ = λΓcontract(Γu, λur, λuu, sqrt(λud), λul)
    Γd′ = λΓcontract(Γd, λdr, sqrt(λdu), λdd, λdl)

    _,K,_ = kernalize(Γd′,Γu′,UP())
    return map(O -> real(_inner(action(K,O),K)),Os)
end

_calObs2(ψ::LGState, Os::Vector, i::Int64, j::Int64, ::LEFT) = _calObs2(ψ,Os,j,i,RIGHT())
_calObs2(ψ::LGState, Os::Vector, i::Int64, j::Int64, ::DOWN) = _calObs2(ψ,Os,j,i,UP())

_calObs2(ψ::LGState,O::AbstractTensorMap, sitei::Tuple, sitej::Tuple) = _calObs2(ψ,[O,],sitei[1],sitej[1],ψ.nn2d[(sitei,sitej)])[1]
_calObs1(ψ::LGState,O::AbstractTensorMap, i::Int64) = _calObs1(ψ,[O,],i)[1]

function _calObs1(ψ::LGState, os::Vector, i::Int64)
    Γ′ = λΓcontract(ψ[i]...)
    return map(o -> real(_inner(Γ′,o,Γ′)), os)
end

```

---

## File: codes/src/observable/operations.jl
```julia

# function densify(A::Vector,codom::ProductSpace = codomain(A[1]), dom::ProductSpace = codomain(A[1]))
#     N = length(A)
#     return TensorMap(cat(map(x -> reshape(convert(Array,x),dim.(codom)...,1,dim.(dom)...),A)...;dims = length(codom) + 1), codom ⊗ ℂ^N, dom)
#     # return TensorMap(cat(map(x -> reshape(x,dim(codom),1,dim(dom)),convert.(Array,A))...;dims = 2), codom ⊗ ℂ^N, dom)
# end

# function densify!(O::Observable)
#     vsd = (O.O1)
#     O.O1 = Dict{Int64,TensorMap}()
#     for (i,os) in vsd
#         O.O1[i] = densify(os)
#     end

#     vsd = O.O2
#     O.O2 = Dict{Tuple,TensorMap}()
#     for (nb,os) in vsd
#         O.O2[nb] = densify(os)
#     end
#     return O
# end
```

---

## File: codes/src/observable/addObs.jl
```julia

function addObs2!(O::Observable,nb::Tuple,J::TensorMap)
    !haskey(O.O2,nb) && (O.O2[nb] = TensorMap[])
    push!(O.O2[nb], J)
    return O
end

function addObs1!(O::Observable,i::Int64,h::TensorMap)
    !haskey(O.O1,i) && (O.O1[i] = TensorMap[])
    push!(O.O1[i], h)
    return O
end

function addObs2!(O::Observable,nbs::Vector,J::TensorMap)
    for nb in nbs
        addObs2!(O,nb,J)
    end
    return O
end

function addObs1!(O::Observable,sites::Union{UnitRange,Vector},h::TensorMap)
    for i in sites
        addObs1!(O,i,h)
    end
    return O
end
```

---

## File: codes/src/observable/observable.jl
```julia
mutable struct Observable <: AbstractOperator
    O2::Union{Dict{Tuple,Vector},Dict{Tuple,TensorMap}}
    O1::Union{Dict{Int64,Vector},Dict{Int64,TensorMap}}
    nnnpath::Union{Nothing,Dict{Tuple,Tuple}}
    values::Dict 
    Observable() = new(Dict{Tuple,Vector}(), Dict{Int64,Vector}(),nothing,Dict())
end
```

---

## File: codes/src/observable/initialize.jl
```julia
initialize!(Map::LatticeMapping, O::Observable) = initialize!(Map.auxLatt,O,Map.nnpairs,Map.banbonds)

# nbs -> aux Latt 
function initialize!(Latt::AbstractLattice, O::Observable, nbs::Vector = ineighbor(Latt),banbonds::Vector = [])
    for nb in keys(O.O2)
        nb ∈ nbs && continue
        isnothing(O.nnnpath) && (O.nnnpath = Dict{Tuple,Tuple}())
        O.nnnpath[nb] = Tuple(findpath(Latt,nb...,banbonds))
    end

    return O
end


```

---

## File: codes/src/LocalSpace/spin.jl
```julia

module TrivialSpinOneHalf

using TensorKit

const pspace = ℂ^2

Sxm = [0 1;1 0] / 2
Sym = [0 -1im;1im 0] / 2
Szm = [1 0;0 -1] / 2

const Sx = TensorMap(Sxm, pspace, pspace)
const Sy = TensorMap(Sym, pspace, pspace)
const Sz = TensorMap(Szm, pspace, pspace)

const SxSx = TensorMap(kron(Sxm,Sxm),pspace ⊗ pspace, pspace ⊗ pspace)
const SySy = TensorMap(kron(Sym,Sym),pspace ⊗ pspace, pspace ⊗ pspace)
const SzSz = TensorMap(kron(Szm,Szm),pspace ⊗ pspace, pspace ⊗ pspace)

const SxSy = TensorMap(kron(Sxm,Sym),pspace ⊗ pspace, pspace ⊗ pspace)
const SySx = TensorMap(kron(Sym,Sxm),pspace ⊗ pspace, pspace ⊗ pspace)

const SxSz = TensorMap(kron(Sxm,Szm),pspace ⊗ pspace, pspace ⊗ pspace)
const SzSx = TensorMap(kron(Szm,Sxm),pspace ⊗ pspace, pspace ⊗ pspace)

const SySz = TensorMap(kron(Sym,Szm),pspace ⊗ pspace, pspace ⊗ pspace)
const SzSy = TensorMap(kron(Szm,Sym),pspace ⊗ pspace, pspace ⊗ pspace)

const SS = SxSx + SySy + SzSz

const Sv = TensorMap(cat(map(x -> reshape(x,2,1,2),(Sxm,Sym,Szm))...;dims = 2), pspace ⊗ ℂ^3, pspace)
const Sh(h::Vector) = h[1] * Sx + h[2] * Sy + h[3] * Sz

const SJ(J::Matrix) = let 
    SSM = [
     SxSx SxSy SxSz;
     SySx SySy SySz;
     SzSx SzSy SzSz
    ]
     return sum(SSM .* J)
end

end

module TrivialSpinOne
using TensorKit
function diagm(A::Pair{Int64, Vector{T}}) where T
    L = abs(A.first) + length(A.second)
    B = zeros(T,L,L)
    for i in 1:length(A.second)
        B[(A.first > 0 ? (i,abs(A.first) + i) : (abs(A.first) + i,i))...] = A.second[i]
    end
    return B
end
diagm(A::Vector) = diagm(0 => A)

const pspace = ℂ^3
const Sz = TensorMap(diagm([1,0,-1]),pspace,pspace)
const S₊ = TensorMap(diagm(1 => sqrt(2)*[1,1]),pspace,pspace)
const S₋ = S₊'
const Sx = (S₊ + S₋) / 2
const Sy = (S₊ - S₋) / 2im 

const SxSx = kron(Sx,Sx)
const SySy = kron(Sy,Sy)
const SzSz = kron(Sz,Sz)
const S2 = TensorMap(diagm(ones(3))*2,pspace,pspace)

const Sx2 = Sx*Sx 
const Sy2 = Sy*Sy 
const Sz2 = Sz*Sz

const Sc = (Sx + Sy + Sz) / sqrt(3)
const Sc2 = Sc*Sc

const SxSy = kron(Sx,Sy)
const SySx = kron(Sy,Sx)
const SySz = kron(Sy,Sz)
const SzSy = kron(Sz,Sy)
const SxSz = kron(Sx,Sz)
const SzSx = kron(Sz,Sx)

const Sh(h::Vector) = h[1] * Sx + h[2] * Sy + h[3] * Sz

const SJ(J::Matrix) = let 
    SSM = [
     SxSx SxSy SxSz;
     SySx SySy SySz;
     SzSx SzSy SzSz
    ]
     return sum(SSM .* J)
end
end


module U₁Spin

using TensorKit

const pspace = Rep[U₁](1//2 => 1, -1//2 => 1)

const Sz = let 
    Op = TensorMap(ones, pspace, pspace )
    block(Op, Irrep[U₁](1//2)) .= 1/2
    block(Op, Irrep[U₁](-1//2)) .= -1/2
    Op
end

const SzSz = kron(Sz, Sz)

const S₊S₋ = let 
    AuxSpace = Rep[U₁](1 => 1)
    OpL = TensorMap(ones, pspace, AuxSpace ⊗ pspace)
    OpR = permute(OpL', ((2,1), (3,)))
    @tensor Op[-1,-2;-3,-4] ≔ OpL[-1,1,-3] * OpR[-2,1,-4]
end

const S₋S₊ = let 
    AuxSpace = Rep[U₁](-1 => 1)
    OpL = TensorMap(ones, pspace, AuxSpace ⊗ pspace)
    OpR = permute(OpL', ((2,1), (3,)))
    @tensor Op[-1,-2;-3,-4] ≔ OpL[-1,1,-3] * OpR[-2,1,-4]
end

const SSxy = (S₊S₋ + S₋S₊) / 2
const SS = SzSz + SSxy

const S2 = TensorMap(ones, Float64, pspace, pspace) * 3 / 4
const Sz2 = Sz*Sz

end
# U₁Spin.SS
# densify([TrivialSpinOneHalf.Sx,TrivialSpinOneHalf.Sy,TrivialSpinOneHalf.Sz]) == TrivialSpinOneHalf.Sv

module SU₂Spin

using TensorKit

const pspace = Rep[SU₂](1//2 => 1)

# S⋅S interaction
const SS = let
    AuxSpace = Rep[SU₂](1 => 1)
    OpL = TensorMap(ones, Float64, pspace, AuxSpace ⊗ pspace) * sqrt(3) / 2.
    OpR = permute(OpL', ((2,1), (3,)))
    @tensor Op[-1,-2;-3,-4] ≔ OpL[-1,1,-3] * OpR[-2,1,-4]
end

const S2 = TensorMap(ones, Float64, pspace, pspace) * 3 / 4

const SS_Casimir = let
    # 两个自旋 1/2 的直积空间    
    # 构造单位算符，稍后我们会根据总自旋 S_tot 修改它的 block
    Op = zeros(Float64, pspace ⊗ pspace, pspace ⊗ pspace)
    
    # 获取 Op 的数据块字典
    # blocks = Op.block/
    
    # 遍历所有融合后的不可约表示 (Irrep)
    # 对于 1/2 x 1/2，Irrep f 将会是 0 (Singlet) 和 1 (Triplet)
    for (f, block) in blocks(Op)
        # f.j 是总自旋 S_tot (例如 0 或 1)
        S_tot = f.j
        
        # S1*S2 = 0.5 * (S_tot(S_tot+1) - S1(S1+1) - S2(S2+1))
        # S(S+1) for spin-1/2 is 3/4
        val = 0.5 * (S_tot * (S_tot + 1) - 0.75 - 0.75)
        
        # 将该 block 的对角元设为计算出的 val
        # block 是一个 Matrix，我们需要加上 val * Identity
        # 这里的 block 维度对应 multiplicity
        n = size(block, 1)
        for i in 1:n
            block[i, i] = val
        end
    end
    Op
end
end



```

---

## File: codes/src/control/scheme.jl
```julia
struct FullSU <: AbstractAlgorithm end
struct FastSU <: AbstractAlgorithm end
mutable struct DynamicSU <: AbstractAlgorithm 
    N::Int64
    count::Int64
    DynamicSU(N::Int64) = new(N,0)
end

struct FastRG <: AbstractAlgorithm end

```

---

## File: codes/src/control/algorithm.jl
```julia

mutable struct SimpleUpdate{Sch} <: AbstractAlgorithm
    scheme::AbstractAlgorithm
    trunc::TensorKit.TruncationScheme
    tol::Float64
    Ns::Vector{Int64}
    τs::Vector{Float64}
    N::Int64
    τ::Float64
    noise::Float64
    ismultithreading::Bool
    SimpleUpdate(
        scheme::AbstractAlgorithm,
        trunc::TensorKit.TruncationScheme,
        tol::Float64,
        N::Int64,
        τs::Vector{Float64},
        τ::Float64,
        noise::Float64,
        ismultithreading::Bool = true
    ) = SimpleUpdate(scheme,trunc,tol,N * ones(Int64,length(τs)),τs,N,τ,noise,ismultithreading)

    function SimpleUpdate(
        scheme::AbstractAlgorithm,
        trunc::TensorKit.TruncationScheme,
        tol::Float64,
        Ns::Vector{Int64},
        τs::Vector{Float64},
        N::Int64,
        τ::Float64,
        noise::Float64,
        ismultithreading::Bool = true
    )
        @assert length(Ns) == length(τs) "Length of Ns and τs is not the same!"
        return new{typeof(scheme)}(scheme,trunc,tol,Ns,τs,N,τ,noise,ismultithreading)  
    end

    function SimpleUpdate(scheme::AbstractAlgorithm,algo::SimpleUpdate)
        return new{typeof(scheme)}(scheme,algo.trunc,algo.tol,algo.Ns,algo.τs,algo.N,algo.τ,algo.noise,algo.ismultithreading)
    end

    function SimpleUpdate(trunc::TensorKit.TruncationScheme)
        return new{FullSU}(FullSU(),trunc,0.0,Int64[],Float64[],0,0.0,0.0,true)
    end

end

mutable struct CTMRG{Sch} <: AbstractAlgorithm
    scheme::AbstractAlgorithm
    ψ_trunc::TensorKit.TruncationScheme
    χ_trunc::TensorKit.TruncationScheme
    tol::Float64
    N::Int64

    function CTMRG(
        scheme::AbstractAlgorithm,
        ψ_trunc::TensorKit.TruncationScheme,
        χ_trunc::TensorKit.TruncationScheme,
        tol::Float64,
        N::Int64
    )
        return new{typeof(scheme)}(scheme,ψ_trunc,χ_trunc,tol,N)  
    end
end

```

---

## File: codes/src/control/direction.jl
```julia

struct RIGHT <: AbstractDirection end
struct UP <: AbstractDirection end
struct LEFT <: AbstractDirection end
struct DOWN <: AbstractDirection end

Base.adjoint(::RIGHT) = LEFT()
Base.adjoint(::LEFT) = RIGHT()
Base.adjoint(::UP) = DOWN()
Base.adjoint(::DOWN) = UP()

function _direction(R::AbstractVector)
    @assert norm(R) ≠ 0
    if dot(R,[0,1]) == 0
        if dot(R,[1,0]) > 0
            return RIGHT()
        else
            return LEFT()
        end
    end 
    if dot(R,[1,0]) == 0
        if dot(R,[0,1]) > 0
            return UP()
        else
            return DOWN()
        end
    end
end
```

---

## File: codes/src/operator/hamiltonian.jl
```julia
# nnnpath: physics Lattice
mutable struct Hamiltonian <: AbstractOperator
    H2::Dict{Tuple,TensorMap}
    H1::Dict{Int64,TensorMap}
    nnnpath::Union{Nothing,Dict{Tuple,Tuple}}
    coordination::Tuple
    partition::Vector
    pspace::ElementarySpace
    function Hamiltonian(H2::Dict{Tuple,TensorMap},
    H1::Dict{Int64,TensorMap})
        return new(H2,H1,nothing,(),[],ℂ^1)
    end
    Hamiltonian() = new(Dict{Tuple,TensorMap}(),Dict{Int64,TensorMap}(),nothing,(),[],ℂ^1)
end



```

---

## File: codes/src/operator/tools.jl
```julia
O1_2_O2_l(A::AbstractTensorMap,pspace::ElementarySpace) = kron(A,isometry(pspace,pspace))
O1_2_O2_r(A::AbstractTensorMap,pspace::ElementarySpace) = kron(isometry(pspace,pspace),A)

_swap_gate(pspace::ElementarySpace) = permute(id(pspace ⊗ pspace) , (2, 1), (3, 4))

# action(K::AbstractTensorMap{T₁,S₁,3,1},O::AbstractTensorMap{T₂,S₂,2,2},::RIGHT) where {T₁,S₁,T₂,S₂} = @tensor C[-1,-2,-3;-4] ≔ K[-1,1,2,-4] * O[-3,-2,2,1]
action(K::AbstractTensorMap{T₁,S₁,3,1},O::AbstractTensorMap{T₂,S₂,2,2}) where {T₁,S₁,T₂,S₂} = @tensor C[-1,-2,-3;-4] ≔ K[-1,1,2,-4] * O[-3,-2,2,1]
_inner(tmp′::AbstractTensorMap{T,S,3,1},tmp::AbstractTensorMap{T,S,3,1}) where {T,S} = @tensor tmp′[1,3,4,2] * tmp'[2,1,3,4]
function _inner(Γ₁::AbstractTensorMap, O::AbstractTensorMap{T,S,1,1}, Γ₂::AbstractTensorMap) where {T,S}
    return @tensor Γ₁[1,2,3,5,6] * O[4,3] * Γ₂'[5,6,1,2,4]
end

"""
    partition_dict_tasks(task_dict::AbstractDict{K, V})

输入: Dict(Key => Path, ...)
输出: Vector{Vector{K}} (即分好组的 Key 列表)

1. 解析 Dict 中每个任务涉及的物理索引集合。
2. 按“最小物理索引”排序，以优化贪心算法的填充效率。
3. 如果任务路径的索引集合不冲突，则归为同一组。
"""
function partition(task_dict::AbstractDict{K, V}) where {K, V}
    # 1. 预处理：将 Dict 转为包含元数据的数组
    # 我们需要 (Key, 原始Path, 占用索引Set, 最小索引Int)
    annotated_items = Vector{NamedTuple{(:key, :occupied, :min_idx), Tuple{K, Set{Int64}, Int64}}}(undef, length(task_dict))
    
    i = 1
    for (key, path) in task_dict
        # 提取路径中涉及的所有索引
        # path 结构: ((idx1, data), (idx2, data), ...)
        indices = [item[1] for item in path]
        
        annotated_items[i] = (
            key = key,
            occupied = Set(indices),
            # 如果路径为空，设为最大整数放到最后；否则取最小值用于排序
            min_idx = isempty(indices) ? typemax(Int) : minimum(indices)
        )
        i += 1
    end

    # 2. 排序：这是贪心算法得到“最少分组”的关键
    # 优先处理涉及索引较小的任务（通常也是位于整个网络左/上方的任务）
    sort!(annotated_items, by = x -> x.min_idx)

    # 3. 贪心分组
    # 结构: [(Keys列表, 该组占用的总索引Mask), ...]
    groups = Vector{Tuple{Vector{K}, Set{Int64}}}()

    for entry in annotated_items
        current_key = entry.key
        current_indices = entry.occupied
        
        placed = false

        # 尝试放入现有组
        for (group_keys, group_mask) in groups
            # 核心判断：当前任务的点集 与 该组已有点集 是否互斥
            if isempty(intersect(current_indices, group_mask))
                push!(group_keys, current_key)
                union!(group_mask, current_indices) # 更新该组的占用掩码
                placed = true
                break
            end
        end

        # 如果所有现有组都冲突，创建新组
        if !placed
            # 新组初始只包含当前任务
            push!(groups, ([current_key], copy(current_indices)))
        end
    end

    # 4. 提取结果：丢弃 Mask，只返回 Key 的列表
    return [g[1] for g in groups]
end

"""
    partition_disjoint_indices(items::Vector{ComplexInterval})

基于“点集互斥”进行分类。
假设 ((1, ...), (3, ...)) 只占用索引 1 和 3，而不占用 2。
这样 (1, 3) 和 (2, 4) 可以放在同一组，从而大幅减少组数。
"""
function partition(items::Vector)
    # 1. 预处理：提取占用的索引点集，并按最小索引排序
    # 我们将数据转换为 (原始数据, 占用的点集)
    annotated_items = map(items) do item
        # 获取两个端点
        idx1 = item[1][1]
        idx2 = item[2][1]
        # 占用点集：只包含端点
        occupied = Set([idx1, idx2])
        return (item=item, indices=occupied, min_idx=min(idx1, idx2))
    end

    # 排序：优先处理靠前的点，有助于贪心算法找到最优解
    sort!(annotated_items, by = x -> x.min_idx)

    # 存放结果：每组是一个 (Item列表, 该组已占用的总点集)
    # 使用 NamedTuple 或 Tuple 来存储 (items, occupied_mask)
    groups = Vector{Tuple{Vector, Set{Int64}}}()

    for entry in annotated_items
        current_item = entry.item
        current_indices = entry.indices
        
        placed = false

        # 2. 尝试放入现有组
        for (i, (group_items, group_mask)) in enumerate(groups)
            # 检查交集：如果当前点集与该组已占用的点集 无交集
            if isempty(intersect(current_indices, group_mask))
                # 可以放入：添加到列表，并更新该组的占用掩码
                push!(group_items, current_item)
                union!(group_mask, current_indices)
                placed = true
                break
            end
        end

        # 3. 如果放不下，创建新组
        if !placed
            # 新组包含当前项，掩码就是当前项的点集
            new_group_items = [current_item]
            new_group_mask = copy(current_indices)
            push!(groups, (new_group_items, new_group_mask))
        end
    end

    # 返回纯粹的 item 列表 (去掉掩码)
    return [g[1] for g in groups]
end
```

---

## File: codes/src/operator/addIntr.jl
```julia

function addIntr2!(H::Hamiltonian,nb::Tuple,J::TensorMap)
    norm(J) < 1e-12 && return H
    if haskey(H.H2,nb)
        H.H2[nb] += J
    else
        H.H2[nb] = J
    end
    return H
end

function addIntr1!(H::Hamiltonian,i::Int64,h::TensorMap)
    norm(h) < 1e-12 && return H
    if haskey(H.H1,i)
        H.H1[i] += h
    else
        H.H1[i] = h
    end
    return H
end

function addIntr2!(H::Hamiltonian,nbs::Vector,J::TensorMap)
    norm(J) < 1e-12 && return H
    for nb in nbs
        addIntr2!(H,nb,J)
    end
    return H
end

function addIntr1!(H::Hamiltonian,sites::Union{UnitRange,Vector},h::TensorMap)
    norm(h) < 1e-12 && return H
    for i in sites
        addIntr1!(H,i,h)
    end
    return H
end
```

---

## File: codes/src/operator/initialize.jl
```julia
initialize!(Map::LatticeMapping, H::Hamiltonian, pspace::ElementarySpace) = initialize!(Map.auxLatt,H,pspace,Map.nnpairs,Map.banbonds)

function initialize!(Latt::AbstractLattice, H::Hamiltonian, pspace::ElementarySpace,nbs::Vector,banbonds::Vector)

    # nnnnb = filter(x -> x ∉ nbs, collect(keys(H.H2)))
    # osites = [(i,[0,0]) for i in 1:length(Latt)]
    # its = map(x -> map(z -> z[2], filter(y -> y[1] == x,nnnnb)),osites)
    # paths = map(x -> findpath(Latt,osites[x],its[x]), 1:length(Latt))

    # for i in 1:length(Latt),j in eachindex(its[i])
    #     H.nnnpath[((i,[0,0]),its[j])] = Tuple(paths[i][j])
    # end
    @time "Initialize Hamiltonian" begin
        zs = zeros(Int64,length(Latt))
        for nb in keys(H.H2)
            zs[nb[1][1]] += 1
            zs[nb[2][1]] += 1
            nb ∈ nbs && continue
            isnothing(H.nnnpath) && (H.nnnpath = Dict{Tuple,Tuple}())
            H.nnnpath[nb] = Tuple(findpath(Latt,nb...,banbonds))
        end
        zs = map(x -> x == 0 ? 1 : x, zs)
        H.coordination = Tuple(zs)

        H.partition = let H2nb = collect(keys(H.H2))
            nb0 = sort(filter(x -> x in nbs, H2nb);by = x -> (x[1][1] + x[2][1]))
            nb1 = sort(filter(x -> x ∉ nbs, H2nb);by = x -> (x[1][1] + x[2][1]))
            if isempty(nb1)
                partition(nb0)
            else
                plens = unique(map(y -> length(y[1]),collect(values(H.nnnpath))))
                nbks = [Dict() for _ in eachindex(plens)]
                for (i,pl) in enumerate(plens)
                    for n in nb1
                        length(H.nnnpath[n][1]) == pl && (nbks[i][n] = vcat(collect.(H.nnnpath[n])...))
                    end
                end
                vcat(partition(nb0), partition.(nbks)...)
            end
        end

        H.pspace = pspace
    end
    flush(stdout)
    return H
end




```

---

