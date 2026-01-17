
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
