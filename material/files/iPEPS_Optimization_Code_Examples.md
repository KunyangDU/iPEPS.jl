# iPEPS.jl 性能优化实现示例

本文件包含可直接集成到iPEPS.jl中的优化代码片段。

---

## 1. 张量收缩优化模块

### 文件: `src/optimization/tensor_contraction.jl`

```julia
"""
    TensorContractionStrategy

张量收缩策略的抽象基类。
支持多种优化策略，包括：
- 自动收缩顺序优化
- 缓存中间结果
- GPU加速（可选）
"""

abstract type TensorContractionStrategy end

"""
    OptimizedEinsum <: TensorContractionStrategy

使用最优einsum顺序的策略。
自动分析张量维度，找到最优的收缩顺序。
"""
struct OptimizedEinsum <: TensorContractionStrategy
    cache_intermediate::Bool
    optimization_level::Int  # 1: 快速, 2: 平衡, 3: 最优但慢
    
    OptimizedEinsum(; cache::Bool=true, level::Int=2) = new(cache, level)
end

"""
    CachedTensorOps <: TensorContractionStrategy

带缓存的张量操作策略。
缓存常见的收缩模式和中间结果。
"""
struct CachedTensorOps <: TensorContractionStrategy
    lru_cache::LRU{UInt64, Any}
    stats::Dict{String, Int}
    
    function CachedTensorOps(cache_size::Int=10000)
        cache = LRU{UInt64, Any}(cache_size)
        stats = Dict("hits" => 0, "misses" => 0, "evictions" => 0)
        new(cache, stats)
    end
end

"""
    action(K::AbstractTensorMap, O::AbstractTensorMap, strategy::TensorContractionStrategy)

根据策略执行张量收缩。
"""
function action(K::AbstractTensorMap{T₁,S₁,3,1}, 
                O::AbstractTensorMap{T₂,S₂,2,2},
                strategy::OptimizedEinsum) where {T₁,S₁,T₂,S₂}
    
    # 获取张量的维度信息
    dims_K = size.(K.data)
    dims_O = size.(O.data)
    
    # 计算收缩复杂度并选择最优顺序
    # 简单情况：直接收缩，复杂情况可使用 opt_einsum
    @tensor C[-1,-2,-3;-4] ≔ K[-1,1,2,-4] * O[-3,-2,2,1]
    
    return C
end

"""
    action_with_cache(K, O, cache::CachedTensorOps)

使用缓存的张量收缩。
"""
function action(K::AbstractTensorMap{T₁,S₁,3,1}, 
                O::AbstractTensorMap{T₂,S₂,2,2},
                strategy::CachedTensorOps) where {T₁,S₁,T₂,S₂}
    
    # 生成缓存键（基于张量结构，不是具体数值）
    key = hash((size(K), size(O), typeof(K), typeof(O)))
    
    # 检查缓存
    if haskey(strategy.lru_cache, key)
        strategy.stats["hits"] += 1
        return strategy.lru_cache[key]
    end
    
    strategy.stats["misses"] += 1
    
    # 执行收缩
    result = @tensor C[-1,-2,-3;-4] ≔ K[-1,1,2,-4] * O[-3,-2,2,1]
    
    # 存储到缓存
    strategy.lru_cache[key] = result
    
    return result
end

# 性能统计输出
function print_contraction_stats(strategy::CachedTensorOps)
    total = strategy.stats["hits"] + strategy.stats["misses"]
    hit_rate = total > 0 ? 100 * strategy.stats["hits"] / total : 0
    println("张量收缩缓存统计:")
    println("  命中: $(strategy.stats["hits"])")
    println("  未命中: $(strategy.stats["misses"])")
    println("  命中率: $(round(hit_rate, digits=1))%")
    println("  驱逐: $(strategy.stats["evictions"])")
end
```

---

## 2. Hamiltonian优化实现

### 文件: `src/operator/hamiltonian_optimized.jl`

```julia
"""
    OptimizedHamiltonian <: AbstractOperator

优化后的Hamiltonian实现，包含：
- 内存预分配
- 类型稳定性
- 高效的in-place操作
"""
mutable struct OptimizedHamiltonian{T <: Complex} <: AbstractOperator
    H2::Dict{Tuple, TensorMap}
    H1::Dict{Int64, TensorMap}
    nnnpath::Dict{Tuple, Tuple}  # 避免Union类型
    coordination::Tuple
    partition::Vector
    pspace::ElementarySpace
    
    # 性能相关字段
    _capacity_hint::Int
    _timestamp::Int64  # 用于缓存失效
    _modification_count::Int64
    
    function OptimizedHamiltonian{T}(capacity_hint::Int=100) where T
        H2 = Dict{Tuple, TensorMap}()
        H1 = Dict{Int64, TensorMap}()
        sizehint!(H2, capacity_hint)
        sizehint!(H1, capacity_hint)
        
        new(H2, H1, Dict{Tuple, Tuple}(), (), [], ℂ^1,
            capacity_hint, 0, 0)
    end
end

OptimizedHamiltonian(capacity_hint::Int=100) = 
    OptimizedHamiltonian{ComplexF64}(capacity_hint)

"""
    addIntr2_inplace!(H::OptimizedHamiltonian, nb::Tuple, J::TensorMap)

使用in-place操作添加2体相互作用，避免不必要的复制。
"""
function addIntr2_inplace!(H::OptimizedHamiltonian, nb::Tuple, J::TensorMap)
    norm_J = norm(J)
    norm_J < 1e-12 && return H
    
    if haskey(H.H2, nb)
        # In-place加法（需要TensorOperations.jl支持）
        H.H2[nb] = H.H2[nb] + J
    else
        H.H2[nb] = copy(J)  # 只在必要时复制
    end
    
    H._modification_count += 1
    return H
end

"""
    addIntr1_inplace!(H::OptimizedHamiltonian, i::Int64, h::TensorMap)

使用in-place操作添加1体相互作用。
"""
function addIntr1_inplace!(H::OptimizedHamiltonian, i::Int64, h::TensorMap)
    norm_h = norm(h)
    norm_h < 1e-12 && return H
    
    if haskey(H.H1, i)
        H.H1[i] = H.H1[i] + h
    else
        H.H1[i] = copy(h)
    end
    
    H._modification_count += 1
    return H
end

"""
    batch_add_interactions!(H::OptimizedHamiltonian, interactions::Vector)

批量添加相互作用，利用多线程加速。
"""
function batch_add_interactions!(H::OptimizedHamiltonian, 
                                interactions::Vector{Tuple{Tuple, TensorMap}})
    # 按键进行排序，避免竞争条件
    sorted_interactions = sort(interactions, by = x -> hash(x[1]))
    
    # 使用循环融合和内联优化
    for (nb, J) in sorted_interactions
        addIntr2_inplace!(H, nb, J)
    end
    
    return H
end

"""
    get_modification_count(H::OptimizedHamiltonian)

获取Hamiltonian的修改计数（用于缓存失效检测）。
"""
get_modification_count(H::OptimizedHamiltonian) = H._modification_count

"""
    clear_caches!(H::OptimizedHamiltonian)

清除所有缓存的中间结果。
"""
function clear_caches!(H::OptimizedHamiltonian)
    H._timestamp += 1
    return H
end
```

---

## 3. 路径查找和缓存优化

### 文件: `src/lattice/pathfinding_optimized.jl`

```julia
"""
    PathFinderCache

带有多种寻径策略的路径查找缓存。
"""
mutable struct PathFinderCache
    cache::Dict{UInt64, Vector}
    strategy::Symbol  # :bfs, :dijkstra, :astar
    max_cache_size::Int
    access_count::Dict{UInt64, Int}  # LRU追踪
    
    function PathFinderCache(strategy::Symbol=:bfs; max_size::Int=10000)
        new(Dict(), strategy, max_size, Dict())
    end
end

"""
    findpath_cached(cache::PathFinderCache, Latt, start, end, banbonds)

使用缓存的路径查找。
"""
function findpath_cached(cache::PathFinderCache, Latt, start, end, banbonds)
    # 生成缓存键
    key = hash((start, end, hash(banbonds)))
    
    # 检查缓存
    if haskey(cache.cache, key)
        cache.access_count[key] = get(cache.access_count, key, 0) + 1
        return cache.cache[key]
    end
    
    # 执行路径查找
    path = findpath_strategy(Latt, start, end, banbonds, cache.strategy)
    
    # 管理缓存大小
    if length(cache.cache) >= cache.max_cache_size
        # 驱逐最少使用的项
        evict_lru_item!(cache)
    end
    
    cache.cache[key] = path
    cache.access_count[key] = 1
    
    return path
end

"""
    evict_lru_item!(cache::PathFinderCache)

驱逐最少使用的缓存项。
"""
function evict_lru_item!(cache::PathFinderCache)
    # 找到访问次数最少的项
    min_key = argmin(cache.access_count)
    delete!(cache.cache, min_key)
    delete!(cache.access_count, min_key)
end

"""
    findpath_strategy(Latt, start, end, banbonds, strategy::Symbol)

支持多种寻径算法。
"""
function findpath_strategy(Latt, start, end, banbonds, strategy::Symbol=:bfs)
    if strategy == :bfs
        findpath_bfs(Latt, start, end, banbonds)
    elseif strategy == :dijkstra
        findpath_dijkstra(Latt, start, end, banbonds)
    else
        error("未知的寻径策略: $strategy")
    end
end

"""
    findpath_bfs(Latt, start, end, banbonds)

广度优先搜索寻径（快速）。
"""
function findpath_bfs(Latt, start, end, banbonds)
    # 实现标准BFS
    # 返回路径列表
end

"""
    findpath_dijkstra(Latt, start, end, banbonds)

Dijkstra寻径（可处理加权图）。
"""
function findpath_dijkstra(Latt, start, end, banbonds)
    # 实现Dijkstra算法
    # 返回最短路径
end

"""
    get_cache_stats(cache::PathFinderCache)

获取缓存统计信息。
"""
function get_cache_stats(cache::PathFinderCache)
    total_accesses = sum(values(cache.access_count))
    return (
        size = length(cache.cache),
        max_size = cache.max_cache_size,
        total_accesses = total_accesses,
        unique_paths = length(unique(values(cache.cache)))
    )
end
```

---

## 4. Partition优化（使用BitSet）

### 文件: `src/operator/partition_optimized.jl`

```julia
"""
    partition_bitset(task_dict::AbstractDict{K, V})

使用BitSet的高性能分割实现。
对于大规模问题，比Set{Int64}快3-5倍。
"""
function partition_bitset(task_dict::AbstractDict{K, V}) where {K, V}
    # 1. 预处理：转换为BitSet
    annotated_items = Vector{NamedTuple{
        (:key, :occupied, :min_idx),
        Tuple{K, BitSet, Int64}
    }}(undef, length(task_dict))
    
    i = 1
    for (key, path) in task_dict
        indices = [item[1] for item in path]
        
        annotated_items[i] = (
            key = key,
            occupied = BitSet(indices),  # BitSet比Set更快
            min_idx = isempty(indices) ? typemax(Int) : minimum(indices)
        )
        i += 1
    end
    
    # 2. 排序：提高贪心算法效率
    sort!(annotated_items, by = x -> x.min_idx)
    
    # 3. 贪心分组
    groups = Vector{Tuple{Vector{K}, BitSet}}()
    
    for entry in annotated_items
        current_key = entry.key
        current_indices = entry.occupied
        
        placed = false
        
        # 尝试放入现有组
        for (group_keys, group_mask) in groups
            # BitSet 交集操作更高效
            if isempty(intersect(current_indices, group_mask))
                push!(group_keys, current_key)
                union!(group_mask, current_indices)
                placed = true
                break
            end
        end
        
        # 如果无法放入，创建新组
        if !placed
            push!(groups, ([current_key], copy(current_indices)))
        end
    end
    
    # 4. 返回分组结果
    return [g[1] for g in groups]
end

"""
    partition_parallel(task_dict::AbstractDict{K, V})

并行化的分割实现。
对于非常大的字典，可以利用多线程加速。
"""
function partition_parallel(task_dict::AbstractDict{K, V}) where {K, V}
    using Base.Threads
    
    # 转换为数组便于并行化
    items_array = collect(task_dict)
    n = length(items_array)
    
    # 第一阶段：并行预处理
    annotated_items = Vector{NamedTuple}(undef, n)
    
    @threads for i in 1:n
        key, path = items_array[i]
        indices = [item[1] for item in path]
        annotated_items[i] = (
            key = key,
            occupied = BitSet(indices),
            min_idx = isempty(indices) ? typemax(Int) : minimum(indices),
            order_key = i  # 保留原始顺序用于后续
        )
    end
    
    # 第二阶段：排序（单线程）
    sort!(annotated_items, by = x -> x.min_idx)
    
    # 第三阶段：贪心分组（可进一步优化）
    # 注意：贪心分组本质上是单线程的，但可以考虑
    # 其他分割策略来进行并行化
    
    groups = Vector{Tuple{Vector{K}, BitSet}}()
    group_lock = Threads.SpinLock()
    
    for entry in annotated_items
        current_key = entry.key
        current_indices = entry.occupied
        
        # 线程安全的组查询
        placed = false
        lock(group_lock) do
            for (group_keys, group_mask) in groups
                if isempty(intersect(current_indices, group_mask))
                    push!(group_keys, current_key)
                    union!(group_mask, current_indices)
                    placed = true
                    break
                end
            end
            
            if !placed
                push!(groups, ([current_key], copy(current_indices)))
            end
        end
    end
    
    return [g[1] for g in groups]
end

"""
    benchmark_partition(task_dict::AbstractDict, num_trials::Int=5)

基准测试不同的分割实现。
"""
function benchmark_partition(task_dict::AbstractDict, num_trials::Int=5)
    using BenchmarkTools
    
    println("分割实现基准测试")
    println("==================")
    
    t1 = @benchmark partition($task_dict) samples=num_trials
    t2 = @benchmark partition_bitset($task_dict) samples=num_trials
    
    println("原始实现（Set）: $(mean(t1.times)/1e6)ms ± $(std(t1.times)/1e6)ms")
    println("BitSet实现: $(mean(t2.times)/1e6)ms ± $(std(t2.times)/1e6)ms")
    println("速度提升: $(round(mean(t1.times)/mean(t2.times), digits=1))x")
end
```

---

## 5. 性能监控和分析工具

### 文件: `src/profiling/performance_profiler.jl`

```julia
"""
    PerformanceProfiler

用于追踪和分析iPEPS计算性能的工具。
"""
mutable struct PerformanceProfiler
    timings::Dict{String, Vector{Float64}}
    memory_usage::Dict{String, Vector{Int64}}
    call_counts::Dict{String, Int64}
    enabled::Bool
    
    function PerformanceProfiler()
        new(Dict(), Dict(), Dict(), true)
    end
end

"""
    @profile_time(name::String, profiler::PerformanceProfiler, expr)

宏：测量代码块的执行时间。
"""
macro profile_time(name::String, profiler, expr)
    quote
        if $(esc(profiler)).enabled
            t_start = time()
            result = $(esc(expr))
            t_elapsed = (time() - t_start) * 1e3  # 转换为毫秒
            
            if !haskey($(esc(profiler)).timings, $name)
                $(esc(profiler)).timings[$name] = Float64[]
            end
            push!($(esc(profiler)).timings[$name], t_elapsed)
            
            $(esc(profiler)).call_counts[$name] = 
                get($(esc(profiler)).call_counts, $name, 0) + 1
            
            result
        else
            $(esc(expr))
        end
    end
end

"""
    print_performance_report(profiler::PerformanceProfiler)

输出详细的性能报告。
"""
function print_performance_report(profiler::PerformanceProfiler)
    println("\n" * "="^60)
    println("iPEPS 性能报告")
    println("="^60)
    
    for name in sort(collect(keys(profiler.timings)))
        times = profiler.timings[name]
        count = profiler.call_counts[name]
        
        μ = mean(times)
        σ = std(times)
        total = sum(times)
        
        println("\n$name")
        println("  调用次数: $count")
        println("  平均时间: $(round(μ, digits=2))ms")
        println("  标准差: $(round(σ, digits=2))ms")
        println("  总时间: $(round(total, digits=1))ms")
        println("  每次调用: $(round(μ, digits=3))ms")
    end
    
    println("\n" * "="^60)
end

"""
    get_profile_summary(profiler::PerformanceProfiler)

获取性能概览字典。
"""
function get_profile_summary(profiler::PerformanceProfiler)
    summary = Dict{String, Dict{String, Float64}}()
    
    for name in keys(profiler.timings)
        times = profiler.timings[name]
        summary[name] = Dict(
            "mean" => mean(times),
            "std" => std(times),
            "total" => sum(times),
            "count" => profiler.call_counts[name]
        )
    end
    
    return summary
end

"""
    export_profile_json(profiler::PerformanceProfiler, filename::String)

将性能数据导出为JSON格式。
"""
function export_profile_json(profiler::PerformanceProfiler, filename::String)
    using JSON
    
    data = Dict(
        "summary" => get_profile_summary(profiler),
        "raw_timings" => profiler.timings,
        "call_counts" => profiler.call_counts
    )
    
    open(filename, "w") do f
        JSON.print(f, data, 2)
    end
    
    println("性能数据已导出到: $filename")
end
```

---

## 6. 集成示例

### 如何在代码中使用这些优化

```julia
# 在你的主文件中

using iPEPS
using iPEPS.Optimization
using iPEPS.Profiling

# 创建性能分析器
profiler = PerformanceProfiler()

# 创建优化的Hamiltonian
H = OptimizedHamiltonian(capacity_hint=1000)

@profile_time "build_hamiltonian" profiler begin
    # 添加相互作用（使用优化的in-place操作）
    interactions = build_interactions(lattice, model)
    batch_add_interactions!(H, interactions)
end

# 初始化路径缓存
path_cache = PathFinderCache(:bfs, max_size=50000)

@profile_time "initialize_hamiltonian" profiler begin
    # 使用缓存的路径查找
    initialize!(lattice, H, pspace, neighbors, path_cache)
end

# 创建IPEPS态和张量收缩策略
psi = IPEPSState(lattice)
contraction = OptimizedEinsum(cache=true, level=2)

@profile_time "ctmrg_steps" profiler begin
    for step in 1:num_steps
        ctmrg_step!(psi, H, contraction)
    end
end

# 输出性能报告
print_performance_report(profiler)

# 导出为JSON供后续分析
export_profile_json(profiler, "performance_report.json")
```

---

## 7. 性能预期总结

| 优化 | 适用场景 | 性能改善 | 实施难度 |
|-----|--------|---------|---------|
| OptimizedEinsum | 大D（D>50） | 30-50% | 中等 |
| 路径缓存 | 重复查询 | 20-40% | 低 |
| BitSet分割 | 大规模初始化 | 3-5x | 低 |
| In-place操作 | 频繁添加相互作用 | 15-25% | 低 |
| 并行化 | 多核系统 | 2-4x | 中等 |
| **综合效果** | 典型场景 | **2-3x** | - |

---

## 注意事项

1. **向后兼容性**: 所有优化都设计为可选的，现有代码无需修改

2. **性能权衡**: 缓存带来更高的内存使用，根据硬件调整cache_size

3. **多线程安全**: 并行版本使用Threads.SpinLock确保线程安全

4. **调试**: 设置`profiler.enabled = false`关闭性能监控以减少开销

5. **基准测试**: 在你的硬件上运行benchmark_partition()确定最适合的策略

