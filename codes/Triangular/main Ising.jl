using TensorKit,Random
include("../src/iPEPS.jl")

Lx = 3
Ly = 3
Latt = XCPeriTria(Lx,Ly)
dataname = "Triangular/data/new"
@save "$(dataname)/Latt_$(Lx)x$(Ly).jld2" Latt
Map = XCPeriTriaMapping(Latt)

D = 8

for h in vcat(1.5:0.1:2.8,3.3:0.1:3.5)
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
