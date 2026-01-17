include("../src/analysis.jl")
dataname = "../codes/Triangular/data/new"

Lx = 3
Ly = 3
@load "$(dataname)/Latt_$(Lx)x$(Ly).jld2" Latt

D = 8
params = (Jxy = 0.070945945945946, Jz = 1.0, h = 3.03)
# params = (Jxy = 1.0, Jz = 1.68, h = 0.0)

@load "$(dataname)/data_$(Lx)x$(Ly)_$(D)_$(params).jld2" data

Sx,Sy,Sz = map(x -> map(y -> data["Obs"][y][x], 1:length(Latt)),1:3)

figsize = (height = (Ly+1)*100, width = (Lx + 1)*100)

fig = Figure()
ax = Axis(fig[1,1];autolimitaspect = true,figsize...,
title = "$(Lx)x$(Ly), D = $(D)\n$(params)")

plotLatt!(ax,Latt;site = true,tplevel = (1,),sitelabel = false,
sitesize = 12*ones(length(Latt))
)

colors = get(colorschemes[:berlin],Sz,(-1/2,1/2))
intensity = 1.5
for i in 1:length(Latt)
    arrowc!(ax,coordinate(Latt,i)...,intensity *Sx[i],intensity *Sz[i],linewidth = 3.0,color = colors[i])
end

Colorbar(fig[1,2],colormap = :berlin,colorrange = (-1/2,1/2),label = L"S_z")

resize_to_layout!(fig)
display(fig)

save("Triangular/figures/pattern_$(Lx)x$(Ly)_$(D)_$(params).png",fig)
save("Triangular/figures/pattern_$(Lx)x$(Ly)_$(D)_$(params).pdf",fig)

@show data["E"]
# dot([Sx[1],Sy[1],Sz[1]],[Sx[4],Sy[4],Sz[4]])/norm([Sx[1],Sy[1],Sz[1]])/norm([Sx[4],Sy[4],Sz[4]])
# norm.(eachcol(hcat(Sx,Sy,Sz)'))
# hcat(Sx,Sy)
