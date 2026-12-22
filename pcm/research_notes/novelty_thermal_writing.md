# 新颖性核查：多个微加热器的热场叠加，在连续 PCM 膜中电写入空间图案（"把热串扰当写入工具"）

日期：2026-12-18　　方法：网络检索（standard + extended）+ 阅读 arXiv / PMC / 出版社页面 / 下载的 PDF 全文。检索范围 2014–2026，含预印本。

核查程度标记：
- **[全文]**：读了全文，或在全文里检索了相关段落；
- **[摘要]**：只读到摘要或出版社摘要页；
- **[二手]**：只从检索片段、综述或别的论文的引用得知，没读到原文。

---

## 0. 一句话结论

**部分已知，而且最接近的先例正好出自 Hu / Gu 课题组本身。** "用少数几个加热器加上热扩散，在一个区域里形成温度梯度，从而得到连续可调的相位梯度；用直接搜索优化每个区域的温度对，实现连续变焦（或连续偏转），所需电极数远少于相位级数"这一核心思路，已由 **Yang, Dao, An, Qiu, Zhang, Hu, Gu, *J. Opt.* 25, 115102 (2023)** 提出并做了仿真（每区两个独立偏置的掺杂 Si 加热器，共 23 个区）。**Popescu, He, Yang, Dao, Gu, Hu, *J. Opt.* 28, 012501 (2026)** 这篇展望又把它作为"控制架构"的核心论点重述了一遍。如果把我们的想法表述成"用热扩散/热串扰实现少电极的连续相位梯度 PCM 超表面"，审稿人（尤其是 Hu 组）会直接说"已经做过"。

**就本次检索而言，仍未见先例的部分**（不能等同于"不存在"）：
1. 利用**熔化阈值**（熔淬非晶化），把**多个独立脉冲加热器在瞬态下叠加**的温度场变成锐利的非晶/晶态边界，并通过各加热器的相对幅度把边界放到**加热器之间（亚加热器间距）的任意位置**。已有工作要么只用单个加热器（边界随幅度从加热器中心向外长：Sun 2025、Ríos 2022、Meng 2023、Wang 2024 VO2），要么用多个加热器但各管各的区域，彼此之间刻意隔热或依赖阈值来"免疫"串扰（Meng 2023、Fang/Chen 2024、Yang 2023 的隔热沟槽）。
2. 把**加热器之间的相对脉冲时序（延迟）**作为写入的设计变量。检索没有找到任何 PCM（或 VO2、热光）器件这样做。
3. 对**多加热器的驱动波形**（幅度、宽度、延迟）做逆向设计，以写出目标 PCM 空间图案，并使用可微/学习的电热+晶化代理模型。已有的逆向设计只针对加热器几何或掺杂（Dao & Hu 2024；Huang 2026；Tara 2026），或只针对稳态温度对（Yang 2023，直接搜索，假设区内温度线性分布）。脉冲优化工作则只追求单加热器开关的鲁棒性（Garud 2024）。
4. 在**连续膜、不设区间隔热**的条件下，让所有加热器的热场互相叠加。

**可以安全使用的表述**（建议）：
> "Building on the zone-gradient concept of Yang et al. (2023) and Popescu et al. (2026), which assumes a linear, steady-state temperature gradient that sets a partial-crystallization fraction, we use the transient superposition of several independently pulsed heaters together with the melt-quench threshold to place amorphous–crystalline boundaries at arbitrary positions between heaters in a continuous PCM film. Relative pulse timing serves as an additional control variable, and the drive waveforms are found by inverse design through a learned electrothermal–crystallization surrogate. To our knowledge, threshold-based boundary placement by multi-heater superposition and timing-controlled writing have not been reported."

**不能使用的表述**：
- "首次提出用热串扰/热扩散实现少电极的连续可调 PCM 超表面"（Yang 2023 已提出）；
- "首次实现电驱动、连续可调偏转角的 PCM 超表面"（Yang 2023 已做连续变焦仿真；Hu 组 SLM 论文也把连续偏转列为像素级控制的目标）；
- "首次用逆向设计控制 PCM 的加热温度分布"（Dao & Hu 2024；Huang 2026；Tara 2026）；
- "N 个电极可写任意相位分布"：N 个加热器、每个有幅度+宽度+延迟，可达的图案最多是一个约 3N 维的连续族，不是任意分布。

**对 Hu 组的定位建议**：把工作定位为他们"梯度调谐"框架的**物理上不同的第二条路线**，而不是全新的概念。他们的路线是：稳态、线性梯度近似、靠部分晶化（依赖成核，Sun 2025 和 Fang/Chen 2024 都指出这条路可重复性差、串扰大）。我们的路线是：瞬态、熔化阈值、确定性边界、时序自由度，并用代理模型处理真实的非线性热场。Popescu 2026 自己承认"真实热场更复杂，简化模型只抓住关键思想"，这正是我们可以切入的缺口。

---

## 1. 最接近的工作

| # | 论文 | 期刊/年份 | 写什么、怎么写（加热器数量；单个/多个；是否用时序） | 与本想法的区别 |
|---|---|---|---|---|
| 1 | **Design of continuously tunable varifocal metalenses** — F. Yang, K. P. Dao, S. An, X. Qiu, Y. Zhang, J. Hu, T. Gu | *J. Opt.* 25, 115102 (2023)，DOI [10.1088/2040-8986/acfbe8](https://doi.org/10.1088/2040-8986/acfbe8) **[出版社页面全文，经工具摘要]** | GSST 变焦金属透镜（4–10 mm 连续可调）。透镜分 23 个同心区，**每区两个独立偏置的掺杂 Si 加热器**，分别位于区的两端，在区内形成温度梯度，温度决定 GSST 圆柱的晶化体积分数，从而决定相位梯度。用直接搜索优化每区的温度对；区内**假设温度线性分布**（RMS 偏差 1.2 K，约 6° 相位误差）；**用隔热沟槽阻断区间传热**。固定脉宽，约 20 µs 达到稳态，**不用时序**。PCM 是分立的 GSST 圆柱（直径 580 nm，周期 1.3 µm），不是连续膜。**仅仿真。** | **概念上最接近**（少电极、热扩散产生梯度、优化驱动参数）。区别：靠稳态部分晶化，不靠熔化阈值；没有亚间距的边界放置；没有时序；区间串扰被抑制而不是利用；梯度假设为线性；没有电热-晶化代理模型。 |
| 2 | **Reconfigurable metasurfaces: from inverse design to implementation**（展望）— C.-C. Popescu, Z. He, F. Yang, K. P. Dao, T. Gu, J. Hu | *J. Opt.* 28, 012501 (2026)，DOI [10.1088/2040-8986/ae3019](https://doi.org/10.1088/2040-8986/ae3019) **[出版社页面全文；参考文献列表未能加载]** | 第 1 节提出"能否在保留连续可调性的同时简化控制架构"，答案是"调一个区域的梯度参数代替逐个原子控制"。第 3 节："在 PCM 超表面中，几十到几千个原子组成的区域的梯度可以通过**在两个电阻加热器之间建立温差**来控制"；"真实热场更复杂，但一个梯度参数即可代替成千上万个自由度"；同样适用于热光超表面（两端加热器的热扩散）。第 2 节的"thermal profile shaping via patterned doping"指掺杂图案化的加热器逆向设计（引用 Dao & Hu）。第 5 节把"相邻像素之间的热串扰"列为待解决问题。**没有提到时序、熔化阈值或连续膜。** | 这就是用户所说的"thermal distribution shaping + pixel-level control"展望的原文内容：它的"热分布塑形"指单个加热器的掺杂逆向设计，而"梯度控制"是两加热器温差。**我们的想法是这条思路的推广**，必须把它作为出发点引用。 |
| 3 | **Microheater hotspot engineering for spatially resolved and repeatable multi-level switching in foundry-processed phase change silicon photonics** — H. Sun, …, J. Hu, N. Youngblood, G. Pavlidis, C. Ríos Ocampo | *Nat. Commun.* 16, 4291 (2025)，DOI [10.1038/s41467-025-59399-6](https://doi.org/10.1038/s41467-025-59399-6) **[全文：Research Square 预印本 v1]** | **单个**多桥掺杂 Si 加热器（Type II：5 座等宽桥；Type III：桥宽 1/1.5/3/1.5/1 µm，形成三角形温度分布）。脉冲能量越大，熔化区从中心向两侧扩展越远，从而得到确定性的多级非晶畴（Sb2Se3、GSST）。作者明确指出：靠随机成核的部分晶化重复性差。引言提到"一根波导上串 N 个器件得到约 2^N 级"的方案，代价是电极数增加。**不用时序。** | 边界位置只由**单个**加热器的幅度决定，几何固定，畴只能从热点中心对称长大。没有多加热器叠加，也不能把边界放到任意位置。它给出了"熔化阈值 → 确定性边界"这一物理依据，对我们有利。 |
| 4 | **Electrical programmable multilevel nonvolatile photonic random-access memory** — J. Meng 等 | *Light Sci. Appl.* 12, 189 (2023)，DOI [10.1038/s41377-023-01213-3](https://doi.org/10.1038/s41377-023-01213-3) **[PMC 全文，经工具摘要]** | **一块连续的 40 nm GSSe 膜上，沿波导排列多对 W-Ti 加热器**，每对加热器只切换自己下方的一段，N 对得到 N+1 个态。另有一对非对称加热器：长的负责重置，短的负责写入，写入能量越大，非晶面积越大（6 个态）。图 3c 的图注提到晶化时"两侧相邻加热器同时工作"；文中说热量会在连续脉冲之间暂存。不讨论叠加设计，也不讨论时序。 | 这是"多个加热器作用在同一块连续 PCM 膜上"最直接的已发表实例。但它是**数字式**的：每个加热器只管自己的区域，非晶面积靠单个加热器的能量控制。没有用叠加把边界放到加热器之间，也没有用时序。 |
| 5 | **Nonvolatile phase-only transmissive spatial light modulator with electrical addressability of individual pixels** — Z. Fang, R. Chen, …, E. Pop, A. Majumdar | *ACS Nano* 18, 11245 (2024)，DOI [10.1021/acsnano.4c00340](https://doi.org/10.1021/acsnano.4c00340) **[全文 PDF]** | 一维 Sb2Se3 透射 SLM，17 个通道，每个"像素"由两个双原子单元组成，间距 1.8 µm，每个像素一条掺杂 Si 纳米线加热器。作者称非晶化时 PCM"由于相变的阈值特性，本质上免疫热串扰"，而**晶化时串扰很大**，因此采用"先全部晶化，再非晶化选中像素"的两步法。演示了 2/4/6 个中心像素非晶化对应的不同焦点，以及 10 个确定性相位级。 | 多加热器，但把阈值当作**抑制**串扰的手段。在 1.8 µm 间距、他们的脉冲参数下，相邻加热器的热场叠加不足以熔化中间区域。我们的想法恰好相反：利用阈值，把叠加场的形状转换成边界位置。它也是间距和脉冲参数选择的直接参照（见"风险"一节）。 |
| 6 | **Thermal Inverse Design: Tailoring the Transient Response of Resistive Micro-Heaters** — M. Huang, J. Zhang, K. P. Dao, J. Hu, H. J. Kim | arXiv [2611.08098](https://arxiv.org/abs/2611.08098)（2026-11） **[HTML 全文，经工具摘要]** | 对掺杂 Si 加热器的**掺杂图案**做逆向设计，使其在脉冲加热的特定时刻达到目标温度分布：均匀性提高 20 倍以上；加热器与二极管串联时抵消热梯度；**按需生成线性温度梯度**。驱动是固定的矩形脉冲，"空间作用编码在掺杂图案里"；梯度在加工后固定，不能运行时调节。正文不以 PCM 为对象（只在引言引用了多级 PCM 工作）。**仅仿真。**（用户原先称其为"Kim et al."，实际第一作者是 Huang。） | 设计变量是加热器结构，不是驱动波形；单个加热器；梯度不可调。说明 Hu 组已经能用单个加热器做出可设计的瞬态梯度。 |
| 7 | **Two-dimensional pixel-level addressable mid-infrared metasurface spatial light modulator** — C.-C. Popescu, …, T. Gu, J. Hu | *Nat. Commun.* 17, 8393 (2026)，DOI [10.1038/s41467-026-75346-5](https://doi.org/10.1038/s41467-026-75346-5)；arXiv [2511.03583](https://arxiv.org/abs/2511.03583) **[全文 PDF]** | 6×6 GSST 透射 SLM，每个像素一个掺杂 Si 加热器和一个二极管选择器，交叉阵列寻址，**像素间距 400 µm**，有效切换面积 60×20 µm，二值强度调制。引言称像素级控制是实现"连续角度的偏转或连续变焦"的前提。 | 一像素一加热器，像素间距远大于热扩散长度，不存在串扰叠加。它代表了"连续可调需要像素级控制"的主流观点，我们的想法是对这一观点的反驳。 |
| 8 | **Electrically reconfigurable non-volatile metasurface using low-loss optical phase-change material** — Y. Zhang, …, T. Gu, H. Zhang, J. Hu | *Nat. Nanotechnol.* 16, 661 (2021)，DOI [10.1038/s41565-021-00881-9](https://doi.org/10.1038/s41565-021-00881-9)；arXiv [2008.06659](https://arxiv.org/abs/2008.06659) **[全文：arXiv PDF]** | 单个金属加热器（兼作反射镜），边界做成曲线以提高温度均匀性，一次切换整个超表面。偏转演示是二值的：非晶态时偏到 +1 级（32°），晶态时为 0 级。中间态只用于光谱连续调谐。 | 全局切换，不涉及空间图案。 |
| 9 | **Electrically driven reprogrammable phase-change metasurface reaching 80% efficiency** — S. Abdollahramezani, …, A. Adibi | *Nat. Commun.* (2022)，DOI [10.1038/s41467-022-29374-6](https://doi.org/10.1038/s41467-022-29374-6) **[PMC 全文，经工具摘要]** | 40 nm 连续 GST 膜，上面是 Au 纳米盘，下面是单个 W 微加热器。梯度超表面（7 原子超胞）在非晶态偏到 +1 级、晶态为 0 级。区域内温差 <12%。不讨论加热器之间的串扰。 | 单加热器全局切换，二值偏转。 |
| 10 | **Phase change plasmonic metasurface for dynamic thermal emission modulation** — Z. Wang, L. Jing, …, S. Shen | *APL Photonics* 9, 010801 (2024)，DOI [10.1063/5.0165663](https://doi.org/10.1063/5.0165663) **[全文 PDF]** | VO2 发射器：纳米棒由中心线连接，中心线兼作焦耳加热器。电压越高，VO2 金属区从中心线向纳米棒尖端扩展越远，由此连续调节发射率；文中说"中心线加热器精确控制纳米棒下方的相变区域"。 | 在 VO2 中用单个加热器的幅度控制边界位置，与 Sun 2025 同类。没有多加热器叠加，也没有时序。 |

补充的较近工作（不进主表）：
- **Ultra-compact nonvolatile phase shifter based on electrically reprogrammable transparent phase change materials** — C. Ríos et al., *PhotoniX* 3, 26 (2022)。五桥加热器，熔化区随脉宽从中心桥扩展到外侧桥。**[二手：本次未重读；见 novelty_partial_state_shape.md 中的全文核查]**
- **A Segmented Heater-Driven, Low-Loss, Reconfigurable Photonic PCM-Based Phase Shifter** — R. Dwivedi et al., arXiv [2512.18800](https://arxiv.org/abs/2512.18800)（2025-12）。15 段宽度渐变的**串联**加热器，同一个脉冲使各段温度不同，得到更平滑的非晶分数与相位级（GeSe）。各段不独立驱动，不用时序。**仅仿真。** **[HTML 全文，经工具摘要]**
- **VO2-based ultra-reconfigurable intelligent reflective surface for 5G applications** — R. Matos, N. Pala, *Sci. Rep.* 12, 4497 (2022)，[PMC8927477](https://pmc.ncbi.nlm.nih.gov/articles/PMC8927477)。连续 VO2 膜下面放 40×40 µm 的可寻址加热像素阵列，写出任意形状的金属贴片（分辨率约 100 µm）。调整像素间距，使相邻像素的转变边缘"刚好重叠，形成无缝连接"，这实际上是在利用相邻热场的叠加，但只用来填平缝隙，不用来放置边界。靠回滞维持图案。毫米波，**仅仿真**。**[全文，经工具摘要]**

---

## 2. 按问题的检索结果

### 问题 1：多加热器/多电极驱动同一块连续 PCM 膜，写出空间变化的态、梯度或细于电极间距的图案

**结论：多加热器写入同一块膜已有先例（Meng 2023、Matos 2022、Yang 2023 的区内两加热器），但没有找到"用叠加把边界放到加热器之间"的工作。**

- Meng et al., *LSA* 2023（见表 #4）：连续 GSSe 膜，多对加热器，每对管一段，属于数字式写入。
- Yang et al., *J. Opt.* 2023（表 #1）：每区两个加热器的温差形成区内梯度。这是"细于电极间距的连续分布"在 PCM 中唯一的先例，但依靠部分晶化而不是边界放置，并且只做了仿真。
- Matos & Pala, *Sci. Rep.* 2022（VO2）：加热像素阵列写任意形状，分辨率约等于像素尺寸。
- Fang/Chen et al., *ACS Nano* 2024（表 #5）：17 个通道独立寻址，靠阈值免疫非晶化串扰，晶化串扰需要绕开。
- 单加热器、靠几何/幅度控制畴大小：Sun 2025、Ríos 2022、Dwivedi 2025、Wang 2024（VO2）。
- 电子 PCM 存储器：专利中有"多个存储区的横向多比特单元"（如 US8649213，各区由不同的约束结构单独编程）和"两个接触面控制开关区位置"（US7791059，**[二手：仅检索片段]**），都靠结构而不是热叠加。电子 PCM 文献把相邻单元的热串扰当成"program disturb"来抑制（多项专利；Burr 等的综述 arXiv [1001.1164](https://arxiv.org/abs/1001.1164) 认为对多数研究者而言这是二阶问题）。**[二手]**
- 激光写入（作为对照，非电写入）：Wang et al., *Nat. Photon.* 10, 60 (2016)，用飞秒脉冲序列在 GST 膜中写入二值或**灰度**图案（透镜、全息图、超材料）**[摘要]**；Wu et al., *Sci. Adv.* 10, eadk1361 (2024)，在 Sb2Se3 膜上激光直写可重写的光子回路 **[二手]**；Wu et al., arXiv [2403.05649](https://arxiv.org/abs/2403.05649)，以及 Radford et al., arXiv [2511.18205](https://arxiv.org/abs/2511.18205)，用逆向设计得到 MMI 上 Sb2Se3 的像素图案并用激光写入 **[摘要]**。这几篇表明"在连续膜上写任意 PCM 图案"本身的光学价值已被认可，但目前全靠激光；后一篇的作者也指出电加热"整块切换、空间分辨率有限"。**电写入连续图案仍是公认的空缺，这对我们有利。**

### 问题 2：刻意利用相邻加热器之间的热串扰或热叠加来写入（任何材料），包括把相对时序作为设计变量

**结论：在 PCM 写入中没有找到；在其他领域，"叠加热源得到目标温度场"是已知的逆问题，"热耦合当作资源"只出现在神经形态电子学里。没有找到任何把相对时序当作空间写入变量的工作。**

- 温度场塑形（不涉及相变写入）：Baffou et al., "Deterministic temperature shaping using plasmonic nanoparticle assemblies", *Nanoscale* 6, 8984 (2014)：先求反问题得到热源密度，再用纳米颗粒布局实现，得到任意形状的均匀温度场。**[摘要]** Tan, Zheng, Wen, Maniatty, *Inverse Probl. Sci. Eng.* (2017)：以嵌入式加热线阵列中每根线的电流为未知量，求表面温度逼近目标分布（Tikhonov 正则化 + 无源反馈），并指出边缘温度只有把阵列延伸到目标区域之外才能控制。**[二手：检索摘要]** 这两篇说明"按叠加求加热器功率"本身不新，新意必须落在阈值、时序和 PCM 动力学上。
- 热光相控阵：主流做法是抑制并补偿串扰（例如 Caltech 288 单元行列寻址热光移相器阵列配合矩阵求逆校正，arXiv [2206.04525](https://arxiv.org/abs/2206.04525) **[二手]**）。用单个曲折加热器或三角形加热器产生线性相位（专利 US10261388；arXiv [2507.15018](https://arxiv.org/abs/2507.15018)）**[二手]**，还有石墨烯纳米加热器沿天线形成温度梯度、偏转 2.3° **[二手]**。这些都靠固定的几何产生梯度，而不是利用多加热器之间的串扰。
- 光盘写入策略（最相似的"时序塑形"类比）：可重写相变光盘用多脉冲写入策略（castle 型、首尾脉冲位置补偿、冷却间隙）控制非晶记录点的形状，并按前后间隔补偿相邻记录点之间的"热干扰"，还要处理相邻轨道的"交叉擦除"（cross-erase，邻道非晶点被再晶化）。**[二手：多项专利，如 US6894965、US7675831、EP1378907]** 这是"用脉冲时序塑造非晶区形状"的成熟工业先例，但只有单个光斑、在时间上串行，不涉及多热源的空间叠加。审稿人可能会举这个例子，应主动引用并说明区别。
- 热敏打印头：标准做法是"历史控制/相邻点补偿"，即按邻点受热调整脉宽，以抑制串扰。**[二手：专利 US4717924、US5608442]** 这是"抑制而非利用"的类比。
- 神经形态电子学把热耦合当作资源：VO2 尖峰振荡器靠衬底热耦合相互作用（"Reconfigurable cascaded thermal neuristors", arXiv [2307.11256](https://arxiv.org/abs/2307.11256)；del Valle et al., *Sci. Rep.* 2020；Parkin 组 *Nat. Commun.* 2024 用热触发元件控制 VO2 振荡器的同步）。**[二手]** 这些用于计算，不用于写空间图案。
- **相对时序**：查询"time-delayed pulses on adjacent heaters…"、"relative pulse delay two heaters…"均未找到任何结果。最接近的是 Meng 2023 说加热器"在连续脉冲之间暂存热量"，以及多级编程中为了让热量散尽而刻意拉开脉冲间隔（Chen 2023 *Nat. Commun.*，约 1 s；arXiv [2307.06216](https://arxiv.org/abs/2307.06216)，最长 30 s）**[二手]**。激光领域有双脉冲（带延迟）飞秒光热控制硅薄膜，并用神经网络代理建模：arXiv [2611.20301](https://arxiv.org/abs/2611.20301) **[二手：仅标题与片段]**。这是时间维的类比，但只有单个热源，属于激光加工。

### 问题 3：在 PCM 超表面中电写入渐变/连续的相位分布（单加热器温度梯度、分段/锥形加热器、电阻分压加热器），以及偏转角可电调的 PCM 器件

- **渐变相位、少电极**：Yang 2023（两加热器/区，仿真）；Popescu 2026（展望）。Huang 2026（arXiv 2611.08098）用掺杂图案得到固定的线性瞬态梯度。这三者都出自同一课题组，说明"用热梯度得到相位梯度"在 Hu 组已经是成形的研究方向。
- **分段/锥形加热器**：Sun 2025（变宽桥）、Dwivedi 2025（渐宽段，串联）。二者都在单个加热器内用几何塑造温度分布，得到的是"畴长随幅度变化"，而不是可编程的空间分布。
- **电阻分压/两端偏压**：Popescu 2026 第 3 节提到，在电光介质（液晶、电化学界面）中，用两对电极施加不同偏压，可在孔径上形成稳态电压梯度；液晶的高阻电极（modal LC lens）是同类思路的老技术。**[液晶部分为二手]** 在 PCM 中，"两端温差"只出现在 Yang 2023 和 Popescu 2026。
- **PCM 偏转角电可调**：已发表的电驱动 PCM 偏转都是二值或离散的。Zhang 2021：0 级 ↔ +1 级（32°）；Abdollahramezani 2022：0 级 ↔ +1 级；Fang/Chen 2024：1D SLM，做了焦点切换，偏转留作将来；Hu 组 2026 SLM：二值强度。**没有找到电驱动、偏转角连续可调的 PCM 超表面实验。** 连续偏转的实验目前只来自其他机制：Hu 组的相干光控制（He, Fang, Hu, *JOSA B* 43, 344 (2026)，arXiv [2510.23592](https://arxiv.org/abs/2510.23592)，大孔径"逐区梯度 + 直接搜索"，仿真）**[二手]**，以及液晶、电光器件。也有"连续变焦 PCM 透镜"的仿真（Cui et al., *J. Opt.* 27, 025104 (2025)，Sb2S3 纳米柱，未说明驱动方式）**[摘要]**。
- **结论**：一个**实验上**做出偏转角连续可调的电驱动 PCM 器件，不论用哪种写入机制，本身都会是有分量的结果。但如果只做仿真，Yang 2023 已经占了"连续可调"这一点，我们的仿真必须在机制上与它区分开。

### 问题 4：对 PCM 器件的电驱动波形（而不是加热器几何）做逆向设计或优化；可微/学习代理模型

- **只针对几何/掺杂的逆向设计**：Dao & Hu, *J. Appl. Phys.* 136, 225101 (2024)，DOI [10.1063/5.0235526](https://doi.org/10.1063/5.0235526)（二值电阻率图，稳态目标温度分布）**[摘要]**；Huang et al. arXiv 2611.08098（瞬态，掺杂图案；明确说"脉冲固定，空间作用编码在掺杂里"）**[全文]**；Tara, Dao, Hu, Majumdar, arXiv [2606.08318](https://arxiv.org/abs/2606.08318)（均匀切换 Sb2S3，有效切换面积提高 10 倍）**[摘要]**。
- **只针对稳态驱动参数的优化**：Yang 2023，对每区温度对做直接搜索，温度到相位用实测光学常数换算，**不含晶化动力学模型**。
- **脉冲优化**：Garud, …, Gu, Hu, Kim, arXiv [2404.14220](https://arxiv.org/abs/2404.14220)（2024），"computer-aided adaptive pulse optimization"：根据光学监测在相变过程中调节电压，目的是提高单加热器开关的寿命（>13,000 次）；同时发现**图案化 PCM 的寿命远高于连续膜**。**[摘要]** 闭环"program-and-verify"多级编程：Chen 2023、NEO-PGA（arXiv 2506.18592）**[二手]**。
- **神经网络代理**：用于超表面光学设计（"Deep neural network enabled active metasurface embedded design", *Nanophotonics* 2022，GSST 放在 Si 加热器上）**[二手]**；Radford et al.（Southampton）用神经伴随模型逆向设计 Sb2Se3 图案，以得到耦合波导阵列的酉矩阵，图案由激光写入 **[二手]**；双脉冲飞秒光热代理（arXiv 2611.20301，激光，硅薄膜）**[二手]**。
- **没有找到**：以多加热器驱动波形（幅度、宽度、延迟）为变量，目标是 PCM 空间图案，并通过可微的电热+熔化/晶化代理求解的工作。这一点在本次检索范围内是空白，也和我们已有的 PCM 代理模型工作直接衔接。

### 问题 5：用微加热器阵列对 PCM 做"热光刻 / 热写入 / 热辅助图案化"

- **热扫描探针写 PCM**：Michel et al., "The potential of combining thermal scanning probes and phase-change materials for tunable metasurfaces", arXiv [2007.07938](https://arxiv.org/abs/2007.07938) / *Adv. Opt. Mater.* (2021)，用加热针尖局部晶化 GeTe，仅仿真 **[摘要]**；另有 *J. Opt. Microsyst.* 1, 013502 (2021) 报道在 GSST 中用热扫描探针光刻做到 <100 nm 线宽 **[二手]**。这类方法是串行的针尖写入，不用固定的加热器阵列。
- **光热光刻（PCM 作抗蚀剂）**：*Light Adv. Manuf.* 2024，约 200 nm 特征 **[二手]**。
- **可编程微加热器阵列**：Goyal, Han, Pashapour, Fischer, "Spatiotemporal thermal modulation and patterning using a programmable 1024 element microheater array", arXiv [2602.22138](https://arxiv.org/abs/2602.22138)（2026）：32×32 个 Pt 加热器，行列寻址，单元 <300 µm，用来图案化液态镓。摘要未提到利用相邻热场叠加或时序。**[摘要]** 光刻掩模专利中有"用加热元件阵列代替激光"的一句话（US7771896）。**[二手]**
- **结论**：没有找到"用固定的电加热器阵列对 PCM 进行热光刻/热写入，并利用叠加和时序提高分辨率"的工作。

### 问题 6（背景）：热光相控阵中利用而非补偿串扰

见问题 2。检索结果都把串扰当作要校正或隔离的对象（矩阵求逆、隔热沟槽、功耗优化）。用固定几何产生线性相位（三角形、曲折加热器）是已知做法。没有找到"刻意利用多加热器串扰来减少电极"的热光相控阵论文。

---

## 3. 风险（审稿人可能会说"已经做过"或"物理上不可行"的地方）

**A. "已经做过"**
1. **Yang 2023 + Popescu 2026**（同一课题组）：少电极、热扩散形成梯度、连续可调、优化驱动参数，这些都已提出。若我们只是在仿真中演示"两三个加热器让相位梯度连续可调"，审稿人会认为只是重复。必须突出熔化阈值导致的边界放置、时序，以及不依赖"线性梯度"假设，并**用 Yang 2023 的线性梯度/部分晶化模型作为对照基线**。
2. **光盘写入策略**：用脉冲时序塑造非晶点形状并补偿热干扰，是几十年的工业实践。我们的新意只能是多热源的**空间**叠加加上时序，而不是"时序能塑造非晶区"这一点本身。
3. **单加热器热点工程**（Sun 2025、Ríos 2022、Wang 2024 VO2）：说明"幅度控制边界位置"已知。我们必须展示单个加热器做不到的事：边界放在两个加热器之间、不对称（闪耀）分布、周期可调。

**B. 物理可行性**
1. **热扩散长度决定叠加能否发生**（自算估计，非文献值）：热扩散长度 L = √(D·t)。SiO2 的 D ≈ 0.87 mm²/s，因此 100 ns 时 L ≈ 0.3 µm，1 µs 时约 0.9 µm。体 Si 的 D ≈ 88 mm²/s，因此 100 ns 时约 3 µm，1 µs 时约 9 µm（薄膜 Si 更小）。Fang/Chen 2024 在 1.8 µm 间距下观察到非晶化"免疫串扰"，说明在他们的条件下相邻加热器的叠加不足以熔化中间区域。要利用叠加，加热器间距必须与脉冲时间内的扩散长度相当，而这正是串扰最强、最难控制的区间。
2. **边界位置对幅度噪声的敏感度**：边界位于 T(x_b) = T_m 处。若幅度有相对误差 ε，则 δx ≈ ε·ΔT(x_b) / |∂T/∂x|。在两个加热器之间，叠加场接近鞍点，梯度最小，所以**最想放边界的地方恰恰最敏感**。掺杂 Si 加热器的电阻随温度明显非线性（Sun 2025：550–600 Ω 升到 900–1200 Ω），热敏打印头文献也报道加热元件之间电阻差异可达 30%。因此很可能需要逐器件标定或闭环控制。
3. **淬火速率与再晶化**：熔淬非晶化需要很高的冷却速率（文献常引 10^9–10^11 K/s，针对 GST 类材料）。多个加热器叠加或错开时间，会延长高温时间、降低局部冷却速率。对于以晶体生长为主的材料，非晶区会从晶态边缘向内再晶化，使记录点缩小（光盘文献中已知）。结果是边界位置不仅由峰值温度决定，还取决于冷却历史。这其实正是需要代理模型的理由，但必须在模型中包含熔化和晶化动力学，只算温度场是不够的。
4. **交叉擦除与写入顺序**：写一个区域时，邻近已写的非晶区会被加热到晶化温度以上，造成部分擦除（Fang/Chen 2024 报道晶化串扰很大；光盘中称为 cross-erase）。因此写入结果依赖历史和顺序，不能把单次写入当作独立的映射。
5. **厚度方向的温度梯度**：GSST 在厚度方向的温差可能很大（"Toward accurate thermal modeling of PCM-based photonic devices", arXiv [2305.14145](https://arxiv.org/abs/2305.14145)：在他们的模型中 GST 层内 ΔT = 31 K，GSST 层内 ΔT = 104 K）**[二手]**，这会导致"埋层非晶"，见本目录 novelty_partial_state_shape.md。若要靠控制熔深得到渐变的非晶深度，可行但很难控制，而且会影响光学响应的单调性。
6. **光学上限**：熔化阈值写出的是二值（a/c）分布。没有渐变深度时，二值光栅的一级衍射效率有理论上限（标量近似下对称二值相位光栅约 40%）。要实现闪耀或高效偏转，必须有渐变深度或亚波长占空比调制，这会把难度转回问题 5 的厚度方向控制。
7. **寿命**：Garud 2024 发现图案化 PCM 的寿命远高于连续膜；Hu 组 2026 SLM 论文也提到盖层分层问题。在连续膜中反复在不同位置熔化，可能引起材料迁移或去湿。
8. **可达图案的维度**："电极少于相位级数"要说清楚：N 个加热器、每个 2–3 个连续参数，只能覆盖一个低维的图案族（例如光栅周期 + 闪耀偏移），不是任意分布。论文中必须给出可达集合的刻画（例如可达的周期范围、边界位置精度），否则会被质疑夸大。

---

## 4. 必须引用的工作

1. Yang, Dao, An, Qiu, Zhang, Hu, Gu, *J. Opt.* 25, 115102 (2023)：梯度调谐、两加热器/区（**最重要**）。
2. Popescu, He, Yang, Dao, Gu, Hu, *J. Opt.* 28, 012501 (2026)：控制架构展望、两加热器温差。
3. Sun et al. (Ríos Ocampo 组), *Nat. Commun.* 16, 4291 (2025)：热点工程，确定性畴。
4. Ríos et al., *PhotoniX* 3, 26 (2022)：多桥加热器部分非晶化。
5. Meng et al., *Light Sci. Appl.* 12, 189 (2023)：同一块连续膜上的多加热器。
6. Fang, Chen et al., *ACS Nano* 18, 11245 (2024)：多通道寻址、阈值使非晶化免疫串扰、晶化串扰大。
7. Popescu et al., *Nat. Commun.* 17, 8393 (2026)：2D 像素级 SLM，"连续可调需要像素级控制"的观点。
8. Zhang et al., *Nat. Nanotechnol.* 16, 661 (2021)；Abdollahramezani et al., *Nat. Commun.* (2022)：电驱动 PCM 超表面与二值偏转。
9. Dao & Hu, *J. Appl. Phys.* 136, 225101 (2024)；Huang et al., arXiv 2611.08098 (2026)；Tara et al., arXiv 2606.08318 (2026)：加热器的热逆向设计。
10. Garud et al., arXiv 2404.14220 (2024)：脉冲自适应优化；连续膜寿命较差。
11. Wang et al., *Nat. Photon.* 10, 60 (2016)：激光写入灰度 PCM 图案。Wu et al., *Sci. Adv.* 10, eadk1361 (2024)，以及 Wu et al. arXiv 2403.05649 / Radford et al. arXiv 2511.18205：激光写入与逆向设计的 PCM 图案。用来说明电写入连续图案的需求。
12. 热场叠加的反问题：Baffou et al., *Nanoscale* 6, 8984 (2014)；Tan et al., *Inverse Probl. Sci. Eng.* (2017)。
13. （建议）光盘多脉冲写入策略与交叉擦除，作为"时序塑造非晶点"的工业先例：可引一篇综述或经典论文（本次只找到专利，需补一篇期刊文献）。
14. （视篇幅）Wang et al., *APL Photonics* 9, 010801 (2024)（VO2 单加热器控制边界）；Matos & Pala, *Sci. Rep.* 12, 4497 (2022)（VO2 加热像素阵列）。

---

## 5. 未能核实的内容

- **Sun 2025**：只读了 Research Square 预印本 v1，正式发表版本的数据（级数、材料）可能不同。
- **Popescu 2026 (J. Opt.)**：正文可读，但参考文献列表未加载。第 3 节"两加热器温差"一句**没有附引用**，因此无法确认他们是否另有实验。他们提到的"即将发表"的工作是相干光控制的大孔径偏转，不是热控制。
- **Yang 2023**：经出版社页面工具摘要阅读，未逐字核对公式和图。
- **"Pixelated electrically driven Sb2Se3 phase-change metasurfaces"**，*Nat. Commun.* 2026（DOI 10.1038/s41467-026-73199-6）：只在检索片段中看到（6×6、Ti 电极加热、像素独立控制），出版社页面需要登录，未能读到；是否涉及像素间热串扰的利用，**未知**。
- **Wang et al., *Nat. Photon.* 2016**：只读到摘要和存储库信息。
- **Brongersma 组 Wang et al., *Nat. Nanotechnol.* 16, 667 (2021)**（"Electrical tuning of phase-change antennas and metasurfaces"，Ag 纳米条兼作天线和加热器）：只读了摘要，未核实其中是否讨论相邻加热器的串扰。
- **Ríos et al. 2020/2021**（石墨烯加热器多级切换，arXiv 2007.07944）：检索片段称"两个类高斯温度分布叠加形成椭圆热区"，但摘要中没有，未能确认是否为两个加热器的叠加。
- **Tan et al. 2017、Baffou 2014、光盘写入策略与交叉擦除、热敏打印头补偿、VO2 神经元热耦合、Caltech 热光移相器阵列、双脉冲飞秒代理（2611.20301）**：均只看到摘要、专利或检索片段。
- **Kim et al., *Nano Lett.* 2019**（VO2 相位调制超表面，条带独立寻址）以及其他 VO2 条带阵列的串扰讨论：本次没有专门检索。
- 电子 PCM 专利中"两接触面控制开关区位置"（US7791059）：只看到检索片段。
- 没有在 Google Scholar 或 Web of Science 中做引文追踪。未检索中文和日文文献，也未检索会议摘要（CLEO、MRS、SPIE），后者可能有尚未成文的类似想法（例如检索中看到 2025 MRS 的"VO2 纳米天线 + TCO 微加热器阵列"摘要，内容未读）。

### 实际执行的检索（按顺序；"ext" 表示 extended 模式）

1. multiple microheaters thermal crosstalk phase-change material metasurface spatial pattern writing
2. phase-change metasurface electrically tunable beam steering angle continuous GSST microheater array
3. "thermal distribution shaping" phase-change metasurface
4. phase-change metasurfaces outlook Journal of Optics 2026 continuously tunable phase-gradient control architecture pixel-level
5. "Reconfigurable metasurfaces: from inverse design to implementation"
6. tunable metasurface zone phase gradient single parameter direct search optimization varifocal continuous tuning 2023 Hu Gu
7. two microheaters temperature gradient phase-change material partial crystallization gradient metasurface beam steering
8. Sun 2025 Nature Communications hotspot engineering microheater phase-change multilevel deterministic amorphous domain
9. phase-change photonic "two heaters" OR "dual heaters" single Sb2Se3 cell independently driven spatial amorphous distribution multilevel
10. exploiting thermal crosstalk between adjacent microheaters to program phase-change material
11. crossed row column heaters thermal superposition coincident heating addressing phase-change pixel array half-select
12. segmented heater GeSe phase shifter non-uniform heating multilevel arXiv
13. electrically written graded crystallization profile phase-change film temperature gradient heater continuous phase gradient metasurface
14. VO2 film multiple microheaters spatially patterned metallic domains reconfigurable metasurface electrically written pattern
15. phase-change memory cell multiple electrodes control position of amorphous region lateral "multi-bit" heater superposition
16. relative pulse delay two heaters thermal interference write pattern phase change sub-pitch resolution
17. inverse design electrical pulse waveform phase-change material programming optimization surrogate neural network electrothermal
18. (ext) multiple independently driven microheaters beneath a continuous phase-change film write spatially varying crystalline amorphous pattern metasurface tunable grating
19. "Pixelated electrically driven Sb2Se3 phase-change metasurfaces"
20. electrically tunable phase-change metalens individually addressable meta-molecules GST nanostrip heaters focal length selectively amorphize
21. thermo-optic optical phased array exploit thermal crosstalk fewer electrodes than phase shifters heater superposition
22. thermo-optic metasurface beam steering lateral temperature gradient heaters at two edges continuous steering angle
23. "thermal crosstalk" as a resource OR "harnessing thermal crosstalk" photonic OR memristor OR neuromorphic
24. thermal lithography phase-change chalcogenide microheater array patterning amorphous marks electrically
25. rewritable optical disc write strategy multi-pulse amorphous mark shape thermal interference adjacent marks compensation
26. thermal scanning probe lithography GSST phase-change metasurface 2021 resolution
27. Wang Rogers Zheludev 2016 Nature Photonics optically reconfigurable metasurfaces photonic devices phase change materials laser written GST
28. Freeform direct-write rewritable photonic integrated circuits phase-change thin films Sb2Se3 laser Science Advances 2024
29. laser grayscale writing graded amorphous crystalline phase-change film continuous phase profile metasurface lens
30. phase-change metasurface pixel pitch limit thermal diffusion heater minimum pixel size crosstalk scaling analysis
31. varifocal metalens phase gradient tuning per zone direct search reduced control complexity phase-change Hu Gu 2023 arXiv
32. "Design of continuously tunable varifocal metalenses" Journal of Optics 2023
33. (ext) continuously tunable varifocal metalens modulating gradients of phase profiles over large regions minimal number independently controlled elements phase change 4 to 10 mm
34. (ext) experimental continuously tunable phase-gradient phase-change metasurface two heaters per zone temperature gradient GSST demonstration 2025 2026
35. deterministic temperature shaping plasmonic nanoparticle assemblies inverse problem heat sources superposition Baffou
36. microheater array arbitrary temperature profile superposition inverse problem heater powers programmable thermal pattern
37. electrically reconfigurable Sb2S3 OR Sb2Se3 metasurface beam steering individually addressable heaters multiple angles 1D array
38. phase-change tunable blazed grating electrically programmable period continuous diffraction angle chalcogenide
39. machine learning optimized programming pulse sequence phase-change photonic multilevel Bayesian optimization pulse shape
40. neural network surrogate phase-change material crystallization electrothermal simulation differentiable inverse design heater pulse
41. electrically programmable multimode interference phase-change Sb2Se3 microheater array pixel pattern inverse design reconfigurable photonics
42. (ext) heater array beneath continuous phase-change layer "sub-pixel" OR "between heaters" amorphous boundary position controlled by relative power
43. "Electrical programmable multilevel nonvolatile photonic random-access memory" Light Science Applications GSSe two heaters
44. optical phased array thermal crosstalk beneficial reduce power consumption steering linear phase gradient heaters crosstalk utilized
45. (ext) time-delayed pulses on adjacent heaters spatiotemporal thermal superposition phase-change amorphization pattern control delay as design parameter
46. Baffou thermoplasmonics temperature resolution limit heat diffusion "thermal-induced" localized heating spatial resolution cannot be confined
47. cross-erase phase-change optical disk adjacent track recrystallization amorphous marks thermal
48. recrystallization during melt-quench growth-dominated phase change amorphous mark shrink crystal growth from rim cooling rate
49. phase-change memory array thermal crosstalk exploited computing neighbouring cells heat coupling spatiotemporal processing
50. thermally coupled Mott neurons VO2 NbOx thermal crosstalk communication neuromorphic Nature
51. thermal print head heating elements history control adjacent element heat compensation pulse width dot size
52. (ext) 2026 arXiv phase-change metasurface continuous beam steering angle electrically few heaters temperature gradient partial amorphization

此外直接打开阅读：IOP 上 Popescu 2026 与 Yang 2023 的页面；arXiv 上 2611.08098、2409.02262、2606.08318、2512.18800、2008.12903、2007.07938、2007.07944、2008.06659（PDF）、2511.03583、2602.22138、2404.14220、2205.14193、2412.07257、2511.18205、2403.05649 的摘要/HTML 页面；PMC 上 Abdollahramezani 2022、Meng 2023、Matos & Pala 2022 的全文；下载并用 pdftotext 提取了 Sun 2025 预印本、Fang/Chen 2024 *ACS Nano*、Hu 组 2026 *Nat. Commun.* SLM、Wang 2024 *APL Photonics*、Dutta 2025 *APL Photonics*（与本题无关，已排除）的全文。
