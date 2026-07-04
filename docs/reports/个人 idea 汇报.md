
**含孔复合材料成形中的路径断连修复与孔边缺陷控制**
Defect-Aware Beam-Connected Toolpath Reconstruction for Continuous-Fiber Extrusion Additive Manufacturing
## 简要说明概要

老师您好，我最近又好好研读了组内最新的一些论文，尤其是关于复合材料加工损伤、孔质量评价、表面完整性以及航空复杂构件精密制造方面的研究，初步整理了一个我想尝试的小课题方向，不知道是否符合组里当前研究的思路。这个方向主要关注普通平面 raster / scanline 路径在遇到孔洞时被切割成离散 components 的问题，导致孔边出现路径断点、空走跳转、重新启停、急转角、局部过填充或欠填充等现象。我希望把它理解为一种路径诱导的孔边制造缺陷来研究，而不仅仅是一个打印路径优化问题。

目前，我在 beam-connected 框架下完成了一个初步原型。在一个含孔板模型案例中，原始 greedy ordering 的最大断跳约为 51.310 mm；经过 feasible graph 和 beam-connected 搜索后，24 个 components 被 23 个短 connector 连通，最大 connector/gap 降到 2.831 mm，没有 rejected connector，没有 hidden bad jump，path_valid=True。这个结果说明几何连通性初步可行，但我也清楚它现在还不能证明制造可靠性或力学改善。
*PS：具体成果汇报参考：[[5.9-5.15 个人工作汇报]]*

在接下来的 12 周左右，我希望先尝试把这个方向做成一个小型规范闭环：梳理文献边界、审计路径算法、进行一些 benchmark 对比，并尝试小规模打印验证。如果老师觉得方向可行，我希望能请您指导我在课题定位、实验设计、评价指标选择和组内研究规范上的思路，也希望能有机会旁听组会，了解师兄师姐们在文献汇报、实验设计和阶段性汇报方面的做法，从而更好地把算法研究和制造实际结合起来。
我希望能通过这个小课题深入接触组里的核心研究和实际制造问题，理解路径规划如何影响孔边质量和缺陷，同时也能锻炼文献调研、算法实现和实验分析能力。如果条件允许，也希望将阶段性成果整理成可展示的成果。

---

## 一、我为什么想做这个课题

课题组内长期关注先进制造过程中的缺陷形成、质量评价和性能影响这条主线，例如复合材料孔加工中的分层、毛刺、孔壁损伤及其对孔质量和疲劳寿命的影响；对难加工材料如 SiCf/SiC、CFRP、CF/BMI 等的加工损伤机理研究；以及涡轮叶片冷却孔、空心叶片、陶瓷型芯等复杂构件在制造过程中的几何精度和表面完整性问题。这些研究都紧密联系真实制造过程中的缺陷和最终结构性能，具有很强的工程实际意义。

在学习您的这些工作的时候，我一直在思考是否可以把老师组里这种“从制造缺陷 → 质量评价 → 性能影响”的逻辑，迁移和拓展到增材制造工艺中去，但始终觉得对于现在的我来说太抽象陌生。在传统孔加工里，孔边的缺陷会成为应力集中源，从而影响结构强度和疲劳行为。在增材制造里，尤其是在连续纤维或复合材料的挤出式打印中，孔的存在会把本来连续的扫描路径切断，导致断点、travel jump、急转角、局部的过填充/欠填充，这些路径诱导的问题从工艺角度来看也很可能成为类似的缺陷源。我希望能够从**制造质量控制的视角**去看这类问题：路径规划究竟会怎样影响孔边质量？孔边路径缺陷又怎样影响后续的应力分布和构件的力学性能？更具体地，我看到您作为通讯作者的最新工作 [Logistic Mapping Multi‐Layer Extreme Learning Machine‐Based Delamination Prediction Method for Carbon Fiber‐Reinforced Plastic Drilling](https://4spepublications.onlinelibrary.wiley.com/doi/epdf/10.1002/pc.71107)，论文结尾处重点提到了“当前实验验证的局限性和未来可能扩展的方向，比如通过迁移学习扩大模型在更多复合材料上的适用性，以及进一步探索基于预测反馈对加工参数的在线控制来改善孔质量”，我很好奇像我目前做的这种路径后处理/孔边修复算法，是否能和组里师兄师姐正在做的复合材料加工质量预测、参数反馈控制、误差补偿建模等实际问题结合起来，而不是停留在我一个本科生的闭门造车中。

我提出这个目前刚萌芽的方向的初衷不是去做一个抽象的路径优化算法，而是希望能把它扎根在真实的制造工程问题中。最近在重复调整 Python 代码、调权重、改 loss 等过程中，我越来越感受到单纯在编程代码里优化路径指标，与真实制造工艺之间的距离有多远。我非常希望把算法研究和切实的制造问题结合起来，让路径规划贴近工艺实际，而不是停留在虚拟指标的改善上。

我对这些实际制造的了解认知非常欠缺，非常渴望能够从老师和课题组同学那里真实理解这些制造问题，而不仅仅是我一个人在算法层面绕着代码转。我非常期待能把自己的算法研究与组内的实验和工艺背景结合起来，融入到更完整、更实际的工程研究流程中去。

---

## 二、我目前对文献边界的理解

我仔细阅读了一些连续路径、连续纤维路径规划和非平面打印方向的工作后，感觉这个方向必须非常谨慎地收窄。

已有工作已经做得很强。例如：
- GCHP 已经解决了全局连续 hybrid path、gap filling 和 curvature optimization 的大框架；
- Jin 等人的 non-retraction path planning 已经关注减少 retraction 和启停问题；
- Fang、Zhang、Wang 等人的 spatial printing with continuous fiber 进一步使用 FEA、principal stress lines、curved slicing 和多轴打印，把连续纤维沿三维最大主应力方向布置，并连接多个承载区域；
- 后续连续碳纤维路径优化工作也已经把最小转弯半径、Bézier 曲线和路径可制造性纳入工具路径解释。

所以我不准备把自己的工作包装成新的 stress-aware infill，也不准备说我要做新的最优连续纤维路径规划。这个叙事太大，也容易和已有工作重叠。

我更想把问题限定为一个低侵入式的 slicer 后处理问题：在不改变已有 planar scanline/raster 主方向、不引入多轴打印、不做 curved slicing 的前提下，针对孔洞切割后产生的离散路径 components，进行 connector-level 的路径重构。我的目标是降低孔边断点、跳转、急转角和局部过填充/欠填充，而不是追求全局最优力学路径。
这个定位相对小，但我觉得更真实，我觉得我作为一个本科生可以尝试在这段时间里进一步调研学习并完成。

---

## 三、我目前已经完成的初步工作

在过去一个半月左右，我尝试了解决含孔路径断连问题的多个方向，包括不同的路径生成和重构策略，例如：

- 普通的 nearest‑neighbor / greedy ordering
- 基于图的广度优先和深度优先重连策略
- 尝试借鉴 Hamiltonian 路径、TSP 变体路径重构
- 简单的 MST/最短连通树方案
- 曲率约束与局部平滑候选路径
- 各类启发式排序和优先级指标（长度、角度、孔边距离、曲率等）的组合

这些不同思路都尝试过，但在多个模型中要么无法保证连通性、要么产生大量不可制造的断点/隐性跳跃，要么产生过长的跳转段。这些尝试帮助我逐步理解问题的本质约束和复杂性。

最后，我暂定采用 **beam‑connected (beam search based) 路径重构框架**来实现第一阶段的优化目标，因为它在保证连通性的前提下能有效控制局部连接距离和转角，从多个候选路径中筛选出相对可执行的连接。基于这一框架，我实现了一个 prototype，用它来验证路径断连是否能被短 connector 重构成更连续的工具路径。
### 算例结果：
*目前一个含中央孔板算例的结果：*
- 原始 greedy max break：51.310 mm
- feasible graph connected：True
- final key：(0, 2.831, 25.854)
- final max gap：2.831 mm
- final long_gap_count：0
- connector count：23
- connector rejected count：0
- hidden bad count：0
- path_valid：True
- 24 个 components 被 23 个短 connector 连通
- 最大 connector/gap 缩减至 2.831 mm
- 没有 rejected connector
- 没有 hidden bad jump
![[个人 idea 汇报-${index}.png]]

这个结果表明该算法在路径断连问题上取得了一个初步但关键的进展：原来存在超过 50 mm 的大跳转段，在 beam‑connected 的重构结果中被压缩到了仅几毫米级的短 connection，同时所有 24 个 components 都被成功连通，没有出现 rejected connector 或 hidden bad jump。更重要的是，这样的几何连通性优化和课题组长期关注的制造缺陷问题有直接的潜在关联。在复合材料孔加工、孔边缺陷评价、以及孔边损伤对最终力学性能影响的研究中，一个核心问题是**缺陷如何产生以及如何影响材料受力状态**。在挤出式增材制造中，被孔洞切割后的扫描路径断点、较长的 travel jump、急转角、断续铺层等，可能会引起：
- **局部应力集中**（类似常规孔加工中的损伤源）
- **材料沉积不连续**（潜在内嵌层间弱界面）
- **孔边过填充/欠填充**（几何质量缺失）
- **路径启停和 travel move 引发的打印工艺扰动**
从这个角度看，初步实现路径的连续性重构，至少在几何空间上消除了显著的过长断跳和无效移动，为后续进一步优化和后处理提供了一个基础框架。尽管还不能直接证明它能改善孔边质量或力学响应，但它为课题组当前在**孔质量评价、缺陷成因分析和最终性能影响预测**等方向提供了一个新的切入点，也可以是一个可以用来理解“制造缺陷如何被路径规划诱导”的分析工具或基准框架：

- 它可以作为一种**低侵入式的后处理模块**，在 slicer 生成路径后修复断点和大跳段，而不用重新设计整个路径生成算法；
- 它可以被用来生成一系列对比路径（有无 connector、不同约束下的 connector），这些对比路径有助于构建打印缺陷与质量指标、力学性能之间的实证关系；
- 它可以与组里已有的孔质量评价体系、孔边损伤检测方法、以及后续的力学验证实验结合起来，形成一个从路径规划 → 缺陷形成 → 质量评价 → 性能影响的整体链条；

因此，这一阶段性的成果**虽然还不能说明连接本身是可制造的或必然带来性能改善**，却在**构建通向制造质量评价和缺陷影响分析的桥梁**。它为下一步定义制造可执行性指标、验证孔边质量差异、以及后续实验设计提供了清晰的起点。

## 四、我准备把问题定义成什么

我准备把输入定义为已经生成的 planar raster 或 scanline components。孔洞将这些路径切断后，会形成多个端点和离散 components。
我的输是在保持原有主扫描方向的基础上，增加或选择少量 connector，使路径尽可能连续，并满足以下制造约束：
- connector 不进入孔洞及其 offset 安全区
- connector 与孔边保持最小 clearance
- connector 两端转角不能过大，必要时用圆角或 Bézier 曲线过渡
- connector 不应明显增加孔边局部过填充
- connector 不应造成新的 hidden jump 或不可执行短段
- 当 material connector 不满足制造约束时，允许退回 travel connector 或局部 fallback，而不是强行挤出连接
我希望把 feasible connector graph 作为算法核心。节点是 component endpoints，边是候选 connector。每条边的代价可以包含 connector 长度、孔边 clearance penalty、曲率 penalty、local fill-error penalty，以及后续可选的 stress-informed penalty。
后续可能考虑用 stress 信息辅助 connector 选择，例如避免在高拉应力区随意横切孔边，或者尽量让局部 connector 与主应力方向不发生严重冲突。但目前整个 infill 不是 stress-aligned，因为主 scanline 方向仍然保持不变。

---

## 五、我后续 8–12 周的工作计划

### 第 1–2 周：把现有算法整理成可审计版本

我会先整理代码和数据结构，把每个 segment、component、endpoint、candidate connector 的信息保存下来。
我计划输出以下文件和指标：
- components 数量
- endpoints 数量
- candidate connectors 数量
- feasible connectors 数量
- connector length 分布
- max connector length
- total connector length
- hidden jump count
- rejected connector count
- shortest connector 与 beam-connected connector 的对比
- 是否穿孔、是否越界、是否进入孔边安全区
这一阶段的目标是让算法结果可复查，而不是只输出一张路径图和无用的csv文件数据。
### 第 3–4 周：加入进一步制造约束

我会考虑在现有 beam-connected 基础上加入制造约束和相关的进一步代码块优化：
1. 孔边几何约束模块，包括 connector 是否穿孔、是否越界、到孔边的最小距离、是否进入 hole-offset forbidden zone 等，使每条 candidate edge 都至少通过初步几何可行性审查；
2. 曲率和平滑约束模块：包括 connector 两端 turn angle、最小转弯半径、sharp turn count。对于不满足条件的 connector，我会尝试用圆角或 Bézier 曲线做局部平滑，并重新检查是否违反孔边 clearance；
3. 局部填充误差约束模块：考虑一种基于路径 buffer 的区域估计方法，用 path buffer 的方式估算沉积区域，对比目标区域，统计全局 underfill/overfill 和孔边 near-hole region 的 local underfill/overfill，并将局部填充误差量化为一个 penalty term，当某个 connector 导致 near‑hole 区域过填/欠填显著增大时，就降低其优先级或将其排除。
最终，这一阶段的代码优化目标是：  
不再仅仅用一个简单的 `path_valid=True/False` 来判断路径是否连通，而是输出一个更细粒度的可制造性评估结果，包括：
- 每条 connector 的几何可行度（穿孔/越界/清晰度）；
- 每条 connector 的曲率与转角可执行性；
- 平滑处理后的路径是否满足所有几何和曲率约束；
- 局部填充误差是否处于可接受范围；
这些指标都将同时被记录和可视化，保障转弯半径模块来支持连续纤维打印，从而支撑下一阶段的 benchmark 比较和制造实验评估。
### 第 5–6 周：建立小型 benchmark 几何库

我计划先做 20–30 个几何测试，而不是只用一个孔板。
初步包括：
- 多孔板（各类偏心）
- 不同孔径
- 不同 scan angle
- 不同 infill spacing
每个几何我会比较几种方法：
- 普通 raster，不做 connector
- raster + 最近邻/最短 connector
- raster + 曲率/clearance 约束 connector
- raster + full multi-objective connector
- 可选的局部 concentric hole reinforcement
这一阶段我希望证明这个方法不是只对一个案例有效。

### 第 7–8 周：做一组最小打印验证
用实际3D打印机打印实物测试。
计划测试内容包括：
- 孔边外观
- 孔径误差
- 孔边局部堆料/缺料
- 打印时间
- retraction 或 travel move 数量
- connector 位置是否形成明显凸起或缺陷
- 不同路径方案的局部质量对比
考虑 Continuous‑Fiber，含纤维复合材料（比如 CF/CFRTPC、双挤出、空间纤维铺放系统）
### 第 9–10 周：做小规模力学测试和失效观察

如果前面打印质量稳定，我计划做小规模 open-hole tensile 或含孔梁三点弯曲验证。
我希望关注的不只是峰值载荷，还包括：
- 初始刚度
- 断裂位移
- 断裂位置
- 裂纹是否从孔边 connector 附近起裂
- 不同路径下孔边缺陷是否改变失效模式
我现在不敢预设一定能显著提高强度。更现实的目标是先证明它不会恶化孔边质量，并观察它是否能降低孔边应变集中或改善失效稳定性。

### 第 11–12 周：整理阶段性汇报和下一步判断

最后两周我会整理成一份阶段性材料，包括：
- 文献定位
- 算法流程
- benchmark 结果
- 打印质量对比
- 如果有力学测试，则加入初步力学结果
- 方法局限性
- 下一步是否值得继续做材料实验或论文工作的判断
我希望到这个阶段能向老师汇报一个完整的数据包资料包，而不是只汇报想法。

---

## 六、我渴望能得到导师您给予的指导

关于这个方向我有几个核心的困惑和希望，非常想听您直接的判断和建议。

首先，我希望您帮我判断这个课题是否适合继续放在组里的研究主线下推进。我现在一直困惑的是，自己做的路径重构看起来像是算法问题，但课题组一直关注的是传统制造中的孔加工缺陷、孔边质量和加工致损机理等实际问题。我想知道我的思路和现有课题组方向是否有实质性的联系，有没有可能真正融入老师和师兄师姐们正在推进的项目，而不是偏题做一个技术孤岛。

其次，我希望老师帮我收窄问题边界。现在我会很容易被“stress‑aware”，“continuous fiber”这类大词吸引，但我也意识到自己现在能力和课题阶段更适合做一个**低侵入、可验证的小问题**。我希望您能帮我判断，这个方向更应该落在**算法层面的完善**、还是更应关注**制造质量评价或者力学性能验证**，或者这三者之间的结合点在哪里。也希望您指导我哪些评价指标更值得优先关注，比如孔边几何质量、路径连续性、打印稳定性，还是直接看开孔构件的力学响应。后续的打印实验也需要您的指导。

最重要的是，我真的希望能够**旁听组会、融入课题组的实际项目**，而不是只靠自己一个人在电脑前天天空想敲代码。我现在最缺乏的就是是对制造问题的整体理解、课题项目设计和实验架构的真实了解。如果老师觉得可行，我希望能固定时间旁听组会，潜心聆听学习课题组内大家的方向和工作思路，定期（比如每隔 2周）向您做一次简短的阶段汇报，汇报我做了什么、遇到什么问题、下一步怎么改。这样的实际聆听交流对我来说非常宝贵，也能让我不偏离真实的工程和科研路径。

---

## 参考文献与相关个人总结

1. [Globally continuous hybrid path for extrusion-based additive manufacturing - ScienceDirect](https://www.sciencedirect.com/science/article/pii/S0926580522000486?via%3Dihub) 这一工作提出了全局连续混合路径（GCHP）来解决挤出式增材制造中路径断点的问题，展示了连续路径如何改善打印质量，是我采用 GCHP 作为 baseline 并在此基础上收敛到含孔 raster components 后处理连接的直接出发点；
2.  [A non-retraction path planning approach for extrusion-based additive manufacturing - ScienceDirect](https://www.sciencedirect.com/science/article/pii/S0736584516302654?via%3Dihub) 此类早期路径规划研究强调减少 retraction 和不必要移动在提升打印质量中的重要性，为我引入路径连续性评价指标、减少 travel jump 作为关键评价目标提供背景（相关连续路径问题在增材制造和 CNC 中都被研究）
3. [Exceptional mechanical performance by spatial printing with continuous fiber: Curved slicing, toolpath generation and physical verification - ScienceDirect](https://www.sciencedirect.com/science/article/pii/S2214860424000940?via%3Dihub) 已完成工作展示了空间打印下连续纤维路径规划与物理验证如何显著提升力学性能，这说明连续纤维和 MAAM/curved slicing 已经发展到了系统化、高性能验证层面，非常高端。因此我的方向规避做完整的 stress‑guided continuous fiber placement，而是收敛降维，聚焦 planar 内 raster 被孔分割后的 connector 层次修复；
4. [Continuous contour-zigzag hybrid toolpath for large format additive manufacturing - ScienceDirect](https://www.sciencedirect.com/science/article/pii/S2214860422002226?via%3Dihub)  zigzag路径可行，这也是我的基础infill路径，在保持连续性和孔洞避让的前提下，整个层面的 Zigzag + contour-parallel 保持分布非常均匀，故以此为基础做优化；

