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