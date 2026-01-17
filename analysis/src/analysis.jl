
using LatticeUtilities
using JLD2
using CairoMakie,ColorSchemes

include("abstract type.jl")

include("lattice/methods.jl")
include("lattice/simple lattice.jl")
include("lattice/composite lattice.jl")
include("lattice/tools.jl")
include("lattice/operations.jl")
include("lattice/plot.jl")
include("lattice/geometry.jl")
# include("lattice/tree.jl")