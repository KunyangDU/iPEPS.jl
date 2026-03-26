# iPEPS.jl 快速参考指南

## 🎯 30秒快速总结

**iPEPS.jl** 是通用的投影纠缠对态Julia库。你的核心卖点是**通用性**。

**三件事要做**：
1. **优化性能** (4周) → 2-3x加速
2. **发表论文** (3个月) → 学术认可
3. **建设社区** (6个月) → 可持续发展

**预期结果**: 6个月内成为量子物理研究的标准工具

---

## 📋 核心数据速查表

### 性能优化优先级

| # | 优化 | 收益 | 难度 | 时间 |
|---|------|------|------|------|
| 1 | 张量收缩优化 | 30-50% | 🟡 | 1周 |
| 2 | 路径缓存 | 20-40% | 🟢 | 3天 |
| 3 | BitSet分割 | 3-5x | 🟢 | 3天 |
| 4 | 多线程并行 | 2-4x | 🟡 | 1周 |
| 5 | In-place操作 | 15-25% | 🟢 | 4天 |

### 推广渠道优先级

| 阶段 | 渠道 | 投入 | 预期 |
|------|------|------|------|
| 0-2月 | GitHub + 论文投稿 | 中等 | 学术认可 |
| 2-4月 | 会议演讲 | 高 | 知名度 |
| 4-6月 | 社区建设 | 中等 | 用户增长 |
| 6-12月 | 生态扩展 | 中等 | 可持续性 |

---

## 🔧 立即可实施的优化

### 1. 路径缓存（最简单，立即实施）

```julia
# 在 src/lattice/pathfinding.jl 中添加

using LRUCache

const PATH_CACHE = LRU{UInt64, Vector}(maxsize=10000)

function findpath_cached(Latt, start, end, banbonds)
    key = hash((start, end, hash(banbonds)))
    
    # 检查缓存
    if haskey(PATH_CACHE, key)
        return PATH_CACHE[key]
    end
    
    # 执行查询
    path = findpath(Latt, start, end, banbonds)
    PATH_CACHE[key] = path
    return path
end
```

**预期提升**: 20-40% （对有重复查询的场景）

---

### 2. BitSet 分割（简单，3天实施）

```julia
# 在 src/operator/partition_optimized.jl 中

function partition_bitset(task_dict::AbstractDict)
    items = []
    for (key, path) in task_dict
        indices = [item[1] for item in path]
        push!(items, (
            key = key,
            occupied = BitSet(indices),  # 改用BitSet
            min_idx = isempty(indices) ? typemax(Int) : minimum(indices)
        ))
    end
    
    sort!(items, by = x -> x.min_idx)
    
    groups = []
    for entry in items
        placed = false
        for (group_keys, group_mask) in groups
            if isempty(intersect(entry.occupied, group_mask))
                push!(group_keys, entry.key)
                union!(group_mask, entry.occupied)
                placed = true
                break
            end
        end
        if !placed
            push!(groups, ([entry.key], copy(entry.occupied)))
        end
    end
    
    return [g[1] for g in groups]
end
```

**预期提升**: 3-5x （用于大规模分割）

---

### 3. 类型稳定性（中等，1周实施）

```julia
# 修改 src/operator/hamiltonian.jl

# 从：
mutable struct Hamiltonian <: AbstractOperator
    H2::Dict{Tuple,TensorMap}
    H1::Dict{Int64,TensorMap}
    nnnpath::Union{Nothing,Dict{Tuple,Tuple}}  # 🔴 不稳定
    # ...
end

# 改为：
mutable struct Hamiltonian{T} <: AbstractOperator
    H2::Dict{Tuple,TensorMap}
    H1::Dict{Int64,TensorMap}
    nnnpath::Dict{Tuple,Tuple}  # 🟢 具体类型
    # ...
end
```

**预期提升**: 10-20% （函数调用性能）

---

## 📝 论文发表清单

### 论文1: 方法论文（最重要）

**标题**: "iPEPS.jl: A Versatile Julia Framework for Infinite Projected Entangled Pair States"

**结构**:
```
1. 介绍 (2页)
   - iPEPS背景
   - 现有工具的局限
   - iPEPS.jl的目标

2. 设计架构 (3页)
   - 通用格点接口
   - Hamiltonian框架
   - 算法实现

3. 性能优化 (2页)
   - 张量收缩优化
   - 缓存策略
   - 基准对比

4. 应用案例 (4页)
   - 案例1: 方形Hubbard
   - 案例2: 三角Heisenberg
   - 案例3: 拓扑有序态

5. 总结 (1页)
```

**目标期刊**:
- Computer Physics Communications (高质量，计算方向)
- SciPost Physics (开源友好)
- Journal of Open Source Software (开源软件方向)

**提交时间**: 2026年4月

---

### 论文2-4: 应用论文（每月一篇）

**论文2**: "Hubbard模型的通用iPEPS研究"
- 投稿: Physical Review B
- 展示: 多个方格点大小和U值
- 时间: 2026年5月

**论文3**: "三角格点反铁磁体的拓扑有序"
- 投稿: Physical Review Letters / B
- 展示: 自定义格点能力
- 时间: 2026年6月

**论文4**: "通用框架的性能优化技术"
- 投稿: Physics Letters A / Review B
- 展示: GPU加速、并行化等
- 时间: 2026年7月

---

## 🎤 会议演讲计划

### 第一个目标会议

**APS March Meeting 2026** (3月下旬，美国)
- 类别: Computational Materials/Physics Methods
- 摘要提交: 2026年1月 ⚠️ **已过截止** 
- 替代方案: 联系组织者提交海报

**建议**: 为2027年做准备

### 其他会议选项

1. **Julia Computing JuliaCon 2026** (7月)
   - 投稿类型: 30分钟技术讲座
   - 截止: 4月左右
   - 听众: 开发者、计算科学家

2. **ICTP Workshop on Tensor Networks** (不定期)
   - 联系: Binder, Verstraete等顶级研究者
   - 可争取特邀讲座

3. **所在国/地区的物理年会**
   - 更容易获得演讲机会
   - 建立本地名誉

4. **在线研讨会** (立即可做)
   - YouTube直播教学
   - Zoom工作坊
   - 成本低、影响广

---

## 📊 社区建设快速启动

### Week 1-2: 基础设施

- [ ] 审查并改进README
  ```markdown
  # iPEPS.jl
  
  ✨ 通用的无限投影纠缠对态库
  
  ## 特色
  - 📦 支持任何格点结构
  - 🎯 灵活的物理模型定义
  - ⚡ 高性能实现
  - 📚 完整的文档和示例
  
  ## 快速开始
  ```julia
  using iPEPS
  latt = SquareLattice(8, 8)
  H = HubbardHamiltonian(latt, U=4.0)
  psi = initialize_ipeps(latt, D=4)
  result = ctmrg_optimize(psi, H)
  ```
  ```

- [ ] 创建CONTRIBUTING.md
- [ ] 设置Issue模板

### Week 3-4: 内容创建

- [ ] 第一个YouTube视频 (10分钟)
  - "iPEPS.jl 5分钟快速开始"

- [ ] 第一篇博客文章
  - "为什么选择iPEPS.jl"

- [ ] Discourse社区创建
  - discourse.julialang.org 建议话题

### Month 2: 互动

- [ ] 回答用户问题
- [ ] 收集反馈
- [ ] 改进文档

---

## 💰 成本-收益分析

### 投资成本

| 项目 | 成本 | 备注 |
|------|------|------|
| 开发优化 | $15-20k | 2-3个月工程师 |
| 论文发表 | $2-3k | 开放获取费 |
| 会议 | $3-5k | 参展或演讲 |
| 社区管理 | $5-10k | 兼职，3-6个月 |
| **合计** | **$25-38k** | 6个月完整推广 |

### 预期回报

| 收益 | 定性价值 | 定量指标 |
|------|---------|---------|
| 学术认可 | 非常高 | 10-50 引用 |
| 用户增长 | 高 | 500-1000 GitHub stars |
| 社区活力 | 中高 | 100-500 活跃成员 |
| 商业机会 | 中等 | 3-5 咨询/合作 |
| **总ROI** | **3-5x** | 学术+商业价值 |

---

## 🚨 风险和缓解措施

### 风险1: 论文被拒
**缓解**: 准备2-3个期刊同时投稿

### 风险2: 性能优化效果不如预期
**缓解**: 提前做基准测试，制定备选方案

### 风险3: 社区没有响应
**缓解**: 积极的社区管理和及时的反馈

### 风险4: 竞争对手抢占市场
**缓解**: 强调通用性差异化，快速执行

---

## 📈 成功标志 (Check-in Points)

### 1个月
- [ ] 完成基础性能优化
- [ ] 发布论文初稿
- [ ] 社区100+成员

### 3个月
- [ ] 2-3x性能提升确认
- [ ] 论文被接受/发表
- [ ] GitHub stars 500+

### 6个月
- [ ] 所有核心优化完成
- [ ] 2-3篇论文发表
- [ ] 月活跃用户200+
- [ ] 社区500+讨论

### 12个月
- [ ] GitHub stars 1000+
- [ ] 10+学术引用
- [ ] 可持续商业模式

---

## 🔗 关键资源链接

### 开发工具
- TensorOperations.jl: 高效张量操作
- Tullio.jl: 简洁的Einstein求和
- Zygote.jl: 自动微分
- CUDA.jl: GPU计算

### 文档和推广
- Documenter.jl: 文档生成
- Pluto.jl: 交互式笔记本
- GitHub Pages: 静态网站
- Discourse: 社区讨论

### 学术渠道
- arXiv: 预印本
- JOSS: 开源软件期刊
- SciPost: 物理开源期刊
- Zenodo: 代码存档

---

## 📞 常见问题快答

**Q: 是否需要立即开始GPU支持?**
A: 不需要。先完成CPU优化，GPU留给第二阶段（+2-3个月）。

**Q: 论文发表需要多久?**
A: 投稿后平均3-6个月见结果（审稿+修改）。现在投稿4月，预期7-10月发表。

**Q: 如何吸引第一批用户?**
A: 
1. GitHub问题(issues)中寻求反馈
2. Stack Overflow物理计算标签
3. Julia Discourse张量网络话题
4. 直接邮件联系相关研究者

**Q: 是否需要全职投入?**
A: 前4周是，之后可以50% + 兼职社区管理。

**Q: 从何处开始?**
A: **立即开始**: 路径缓存优化（3天）+ GitHub优化（1周）

---

## 🎯 下周行动清单

### 任务优先级

🔴 **本周必做**:
- [ ] 基准化当前性能
- [ ] 启动路径缓存优化
- [ ] 审查GitHub仓库

🟡 **本周应做**:
- [ ] 草拟论文大纲
- [ ] 列出目标用户
- [ ] 规划视频内容

🟢 **本周可做**:
- [ ] 研究竞争方案
- [ ] 联系潜在合作者
- [ ] 准备演讲摘要

### 具体任务

```
Monday:
  [ ] 基准测试当前性能
      命令: @time ctmrg_iteration!(psi, H, 10)
      
Tuesday:
  [ ] 实现路径缓存
      文件: src/lattice/pathfinding_cached.jl
      
Wednesday:
  [ ] 测试和性能验证
      基准: partition_benchmark.jl
      
Thursday:
  [ ] GitHub优化
      更新: README.md, CONTRIBUTING.md
      
Friday:
  [ ] 周总结和规划
      会议/笔记
```

---

## 📚 推荐阅读

### 快速读物（30分钟）
- 本执行总结 ✓
- GitHub优化最佳实践
- Julia性能优化指南

### 深入学习（2-3小时）
- 完整的性能优化报告
- 代码实现示例
- 推广策略详细版本

### 参考资源（随时查阅）
- Julia官方文档: docs.julialang.org
- TensorNetwork论文: arXiv:1402.0660
- iPEPS综述: arXiv:1903.10563

---

## 💬 最后建议

1. **专注于通用性** - 这是你的核心优势，不要为了性能而牺牲它

2. **快速行动** - 张量网络领域竞争激烈，要快速建立市场地位

3. **学术优先** - 在学术界建立声誉是商业成功的基础

4. **听取反馈** - 用户的声音比任何营销都重要

5. **坚持一致性** - 持续的改进和沟通比一次大爆发更重要

---

**文档版本**: 1.0  
**最后更新**: 2026年3月25日  
**建议审阅周期**: 每月一次  

下一个检查点: 2026年4月25日

