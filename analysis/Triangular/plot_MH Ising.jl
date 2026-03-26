include("../src/analysis.jl")
using DelimitedFiles
dataname = "../codes/Triangular/data/new"

Lx = 3
Ly = 3
@load "$(dataname)/Latt_$(Lx)x$(Ly).jld2" Latt

D = 10
lsh = vcat(1.5:0.04:2.86,2.9:0.01:3.2,3.24:0.04:3.5)
# proj = [0,0,1]
lsSpo = zeros(length(lsh),length(Latt),3)
params = (Jxy = 0.070945945945946, Jz = 1.0)

for (i,h) in enumerate(lsh)
tmpparams = merge(params,(h = h,))

@load "$(dataname)/data_$(Lx)x$(Ly)_$(D)_$(tmpparams).jld2" data

Sx,Sy,Sz = map(x -> map(y -> data["Obs"][y][x], 1:length(Latt)),1:3)
lsSpo[i,:,:] = hcat(Sx,Sy,Sz)
# lsSp[:,i] = sum.([Sx,Sy,Sz]) / length(Latt)
end

lsSp = sum(lsSpo,dims = 2)[:,1,:] ./ length(Latt)
lsSxy = (@. sqrt(lsSp[:,1]^2 + lsSp[:,2]^2) )
lsSz = lsSp[:,3]

figsize = (height = 200, width = 400)

fig = Figure()
axxy = Axis(fig[1,1];figsize...,
title = "$(Lx)x$(Ly), D = $(D)",
titlesize = 18,
xlabelsize = 20, ylabelsize = 20,
xlabel = L"h",ylabel = L"S_{xy}")
axz = Axis(fig[2,1];figsize...,
xlabelsize = 20, ylabelsize = 20,
xlabel = L"h",ylabel = L"S_{z}")



# lines!(axxy,collect(extrema(lsh)),ones(2)/6,color = :grey,linestyle = :dash)
scatterlines!(axxy,lsh,lsSxy,linewidth = 2,color = :red)
scatterlines!(axz,lsh,lsSz,linewidth = 2,color = :red)
# scatter!(axxy,3.07,0.0)
# xlims!(axxy,extrema(lsh))
# xlims!(axz,extrema(lsh))
xlims!(axxy,2.9,3.2)
xlims!(axz, 2.9,3.2)
ylims!(axxy,-0.005, 0.04)
ylims!(axz,1/6 - 0.02, 1/2+0.02)

hidexdecorations!(axxy,ticks = false,grid = false)

resize_to_layout!(fig)
display(fig)

save("Triangular/figures/total_MH_$(Lx)x$(Ly)_$(D)_$(params)_$(length(lsh)).png",fig)
save("Triangular/figures/total_MH_$(Lx)x$(Ly)_$(D)_$(params)_$(length(lsh)).pdf",fig)





D = 10

# 保存为 txt 文件（默认以制表符 \t 分隔，也可以指定其他分隔符）
writedlm("$(dataname)/Sx_$(Lx)x$(Ly)_$(D)_$(params)_$(length(lsh)).txt", lsSpo[:,:,1])
writedlm("$(dataname)/Sy_$(Lx)x$(Ly)_$(D)_$(params)_$(length(lsh)).txt", lsSpo[:,:,2])
writedlm("$(dataname)/Sz_$(Lx)x$(Ly)_$(D)_$(params)_$(length(lsh)).txt", lsSpo[:,:,3])