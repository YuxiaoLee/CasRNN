# 新颖性核查：部分相变态的几何（Claim B）与模型闭环多级编程（Claim A）

日期：2026-12-15　　方法：网络检索 + 阅读 arXiv 全文 / 开放摘要（2015–2026，含预印本）。

核查程度标记：
- **[全文]**：读了全文或检索了全文相关段落；
- **[摘要]**：只读到摘要或出版社页面；
- **[二手]**：只从别的论文引用或检索片段得知，没读到原文。

---

## 0. 一句话结论

- **Claim B（几何决定可读性/可编程性）：部分已知。** "部分态在空间上是局域畴还是弥散混合"、"横向确定性畴比靠成核更可重复"、"厚 GSST 在厚度方向有温度梯度、非晶化不完全"、"激光部分非晶化更适合用双层模型而不是 EMT" 都已有人说过。**但没有找到任何工作**指出：电热底部加热会形成"埋层非晶"，使反射率 R(X) 不单调（先升后降）、无法唯一反推 X；也没有人给出"膜厚 × 脉冲模式 → 横向条带还是分层"的设计规则，或对相机波段读出的影响。
- **Claim A（学习代理模型 + 潜在材料码 + 贝叶斯推断的闭环编程）：在 PCM 光子学里，就本次检索范围而言是新的；放到更广的存储器编程领域则部分已知。** PCM 光子学的闭环编程目前都是启发式 program-and-verify（NEO-PGA、Chen 2023、Garud 2024）。但在忆阻器里，"顺序贝叶斯推断器件物理参数 + RL 生成写脉冲" 已有先例（Yang et al., AICAS 2025）。

---

## 1. 部分非晶化/晶化的空间形状（问题 1）

### 1a. 横向、确定性畴（热点工程、桥式/分段加热器）

1. **Microheater hotspot engineering for spatially resolved and repeatable multi-level switching in foundry-processed phase change silicon photonics** — Sun, Lian, …, Hu, Youngblood, Pavlidis, Ríos Ocampo, *Nat. Commun.* 16, 4291 (2025)。DOI [10.1038/s41467-025-59399-6](https://doi.org/10.1038/s41467-025-59399-6)；arXiv [2407.00059](https://arxiv.org/abs/2407.00059)。**[全文：arXiv 版]**
   - 用多桥、变宽的掺杂 Si 加热器塑造热点，使多级态由"嵌在晶态里的非晶畴的长度"决定。器件为 30 nm Sb2Se3/GSST；GSST 在 15.5/16/16.3 V 下的畴长分别为 2.7/8.1/8.5 µm。文中明确说，依赖随机成核的部分晶化不可重复。
   - **没有讨论**厚度方向的分层，也没有讨论光学响应是否随分数单调。这是 B 必须引用的"横向畴 = 确定性"先例。

2. **Ultra-compact nonvolatile phase shifter based on electrically reprogrammable transparent phase change materials** — Ríos, Du, Zhang, …, Hu, *PhotoniX* 3, 26 (2022)。DOI [10.1186/s43074-022-00070-4](https://doi.org/10.1186/s43074-022-00070-4)；arXiv [2105.06010](https://arxiv.org/abs/2105.06010)。**[全文]**
   - 五桥加热器：增大脉宽时，熔化区从中心桥逐步扩展到外侧桥，于是用单个部分非晶化脉冲（388 nJ）即可得到中间态。这是 Sun 2025 的前身。

3. **Non-volatile electrically programmable integrated photonics with a 5-bit operation** — R. Chen et al., *Nat. Commun.* 14, 3465 (2023)。DOI [10.1038/s41467-023-39180-3](https://doi.org/10.1038/s41467-023-39180-3)；PMC [PMC10261021](https://pmc.ncbi.nlm.nih.gov/articles/PMC10261021/)。**[全文，经工具摘要]**
   - 约 20 nm Sb2S3，PIN 加热器，靠多个相同脉冲加动态反馈得到 32 级。显微镜下可见"几块分离的斑块 / 随脉冲长大的区域"。
   - 作者推测：长而慢的非晶化脉冲"垂直温度梯度更小"，可能让较厚的层完全转变（未测量）。这和我们"长脉冲 → 横向条带"的论点部分重合，需要引用。

4. **Deterministic quasi-continuous tuning of phase-change material integrated on a high-volume 300-mm silicon photonics platform** — R. Chen, Tara, …, Majumdar, *npj Nanophotonics* 1, 7 (2024)。DOI [10.1038/s44310-024-00009-6](https://doi.org/10.1038/s44310-024-00009-6)。**[摘要]**
   - 把 Sb2S3 做成分段，每段只取全晶或全非晶，以确定性方式得到 5（N+1）或 8（2^N）个等间距级。思路是"用几何离散化回避部分态"。

5. **Electrical programmable multilevel nonvolatile photonic random-access memory** — Meng et al., *Light Sci. Appl.* 12, 189 (2023)。DOI [10.1038/s41377-023-01213-3](https://doi.org/10.1038/s41377-023-01213-3)；arXiv [2203.13337](https://arxiv.org/abs/2203.13337)。**[摘要]**
   - 用一对非对称加热器在 GSSe 中做部分非晶化，得到 6 个态（横向不对称热场）。

6. **Nonvolatile Multilevel Switching of Silicon Photonic Devices with In2O3/GST Segmented Structures** — C. Zhang et al., *Adv. Opt. Mater.* 11, 2202748 (2023)。**[二手：只从 Sun 2025 的参考文献得知]**
   - Sun 等引用它作为"控制热点大小实现部分晶化/非晶化"的例子。

7. **A Segmented Heater-Driven, Low-Loss, Reconfigurable Photonic Phase-Change Material-Based Phase Shifter** — Dwivedi, Yadav, …, Noé, Pavanello，arXiv [2512.18800](https://arxiv.org/abs/2512.18800)（2025-12，纯仿真）。**[全文]**
   - 35 nm GeSe 在截面内加热不均，不同位置先后熔化。PWM/PAM 下相移级极不均匀，1 ns 或 0.01 mW/µm 的步进就能跳 0.175π–0.44π。作者提出宽度沿传播方向渐变的分段加热器，让非晶化沿长度方向渐进，得到"上百个均匀间距的级"。
   - **这是与 B "几何决定可编程性"思想最接近的工作**。但它针对波导相移（单调、无干涉），不涉及反射读出、非单调或膜厚规则。

8. **Spatially-Controlled Planar Guided Crystallization of Low-Loss Phase Change Materials for Programmable Photonics** — Bentata, Taute, …, Genevet, Cueff, *Adv. Mater.* (2025)。DOI [10.1002/adma.202506609](https://doi.org/10.1002/adma.202506609)；arXiv [2504.16603](https://arxiv.org/abs/2504.16603)。**[摘要]**
   - 用通道/储层引导 Sb2S3 定向晶化，横向晶化前沿可控，在 SiN MZI 中实现 10 个相位级。

### 1b. 厚度方向（纵向）的温度梯度与不完全非晶化

9. **Toward accurate thermal modeling of phase change material-based photonic devices** — Aryana, Kim, Popescu, Vitale, Bae, Lee, Gu, Hu, *Small* 19, 2304145 (2023)。DOI [10.1002/smll.202304145](https://doi.org/10.1002/smll.202304145)；arXiv [2305.14145](https://arxiv.org/abs/2305.14145)。**[全文]**（我们的仿真验证基准）
   - 指出熔化焓、玻璃化处的热容跳变、液相热导率决定非晶化。GSST 厚度方向温差可达约 104 K（GST 为 31 K），相同条件下 GSST 的非晶化分数比 GST 落后最多 48%。实验中加热器边缘和角落不变色，即部分非晶化。
   - 只给出"非晶化分数"，**没有**把非晶区的几何和光学读出联系起来。

10. **Electrically reconfigurable non-volatile metasurface using low-loss optical phase-change material** — Y. Zhang, …, Gu, H. Zhang, Hu, *Nat. Nanotechnol.* 16, 661 (2021)。DOI [10.1038/s41565-021-00881-9](https://doi.org/10.1038/s41565-021-00881-9)；arXiv [2008.06659](https://arxiv.org/abs/2008.06659)。**[全文]**
    - 250 nm GSST meta-atom 在 5 µs 内厚度方向温差仅约 4 K，因此部分**晶化**形成的中间态是"弥散的晶/非晶混合"，作者用 EMT 提取晶相分数。文中明确把它与"波导器件中晶/非晶空间局域"的中间态对比。
    - 这是"部分态可以是 EMT 型或局域型"的直接先例。注意它是**部分晶化**，不是我们的部分非晶化（RESET）。

11. **Multi-Level Electro-Thermal Switching of Optical Phase-Change Materials Using Graphene** — Ríos, Zhang, …, Gu, Hu, *Adv. Photonics Res.* 2, 2000034 (2021)。arXiv [2007.07944](https://arxiv.org/abs/2007.07944)。**[全文]**
    - 390 nm GSST meta-atom 约需 5 µs 才能让上下表面温度一致，作者认为"长脉冲序列有利于整个 meta-atom 均匀转变"；冷却时上下表面温差最大 50 K。中间态用 Lorentz–Lorenz EMT；石墨烯加热器上只有中心椭圆区域转变。
    - 这和我们"长脉冲有利"的结论部分重合，需要引用。

12. **Understanding and Circumventing Failure Mechanisms in Chalcogenide Optical Phase Change Material Ge2Sb2Se4Te** — Popescu, Aryana, …, Ríos Ocampo, …, Kim, Gu, Hu, *Adv. Opt. Mater.* 13, 2402751 (2025)。DOI [10.1002/adom.202402751](https://doi.org/10.1002/adom.202402751)；arXiv [2409.12313](https://arxiv.org/abs/2409.12313)。**[全文]**
    - 180 nm GSST，掺杂 Si 加热器，截面 STEM/HR-TEM：
      - 早期循环中，经 33 V/15 µs 非晶化后，薄膜**顶部**仍有富 Sb/Te 的针状晶体；
      - 约 2500 次循环后，两相随机弥散：富 Ge/Se 相非晶，富 Sb/Te 相晶态；
      - 30 µs 的更强脉冲可以几乎全部非晶化。
    - 作者把它归因于**非一致熔化**，而不是热梯度：他们的 FEM 只给出厚度方向约 1 K 的温差。
    - 这是 Hu 组平台上部分非晶化截面形貌的**直接实验证据**。"顶部残留晶体"与我们的埋层几何一致，但机理解释不同（见第 7 节风险）。

13. **Modeling Electrical Switching of Nonvolatile Phase-Change Integrated Nanophotonic Structures with Graphene Heaters** — Zheng, Zhu, Xu, Dunham, Majumdar, *ACS Appl. Mater. Interfaces* 12, 21827 (2020)。arXiv [2002.00749](https://arxiv.org/abs/2002.00749)。**[全文，关键词检索]**
    - 纯仿真：GST 横向加热均匀，但垂直方向温度梯度大（约 100 K），厚膜或高功率会导致重新非晶化。

14. **Compact Non-Volatile Multilevel Sb2Se3 Electro-Optical Switching in the Mid-Infrared Group-IV-Photonics Platform** — Soref, De Leonardis, De Carlo, Passaro，arXiv [2401.15999](https://arxiv.org/abs/2401.15999)（2024，纯仿真；期刊版本未核实）。**[全文]**
    - 顶部石墨烯加热，把"相变程度"定义为"非晶化深度 / 膜厚"，即纵向分层的部分非晶化，得到 41 级。光学上只用 slot 内的平均折射率，没有讨论分层带来的干涉或非单调。

15. **Intermediate Phase-Change States with Improved Cycling Durability of Sb2S3 by Femtosecond Multi-Pulse Laser Irradiation** — K. Gao, …, T. Mei, *Adv. Funct. Mater.* 31, 2103327 (2021)。DOI [10.1002/adfm.202103327](https://doi.org/10.1002/adfm.202103327)。**[摘要，仅机构库页面]**
    - 飞秒激光从上方部分非晶化 Sb2S3。因为强度沿深度不均，作者提出"双层模型"（非晶层 + 晶层），比混合（EMT）模型更好地拟合实验；相变程度定义为非晶化深度 / 膜厚。
    - **这是"分层部分态 → 薄膜光学"最直接的先例**，但它是激光（顶部非晶），不是电热底部加热（埋层非晶）。未能核实它是否讨论了非单调或读出歧义。

### 1c. 有效介质（EMT）是默认假设

16. **A scheme for simulating multi-level phase change photonics materials** — Y. Wang, Ning, Lu, Bosman, Simpson, *npj Comput. Mater.* (2021)。DOI [10.1038/s41524-021-00655-w](https://doi.org/10.1038/s41524-021-00655-w)；arXiv [2107.02035](https://arxiv.org/abs/2107.02035)。**[全文]**
    - Gillespie 元胞自动机 + EMT（Lorentz–Lorenz）+ Fresnel。把 3D 温度重采样到 2D 网格，假设膜比晶粒薄，因此**忽略深度方向结构**。用模型离线优化激光参数，得到 8 个以上透射级。

17. **Multi-Level Optical Switching by Amorphization in Single- and Multi-Phase Change Material Structures** — Wredh, Wang, Yang, Simpson, *Adv. Opt. Mater.* 12, 2301835 (2024)。DOI [10.1002/adom.202301835](https://doi.org/10.1002/adom.202301835)；arXiv [2308.04295](https://arxiv.org/abs/2308.04295)。**[全文]**
    - 区分"本征"多级（非晶基体中的纳米晶，EMT）和"外在"多级（改变晶化长度/面积）。指出"部分非晶化在文献中很少被展示"，并在 20 nm GST 中用 ns 激光得到 16 级。用 GST/GeTe 多层叠层设计离散反射级，需要考虑层间干涉。
    - **没有**讨论单层内的纵向分层。可用来说明"埋层分层"是 EMT 和横向面积之外的第三种情形。

18. **Behavioral modeling of integrated phase-change photonic devices for neuromorphic computing applications** — García-Cuevas Carrillo, …, Wright, *APL Mater.* 7, 091113 (2019)。DOI [10.1063/1.5111840](https://doi.org/10.1063/1.5111840)。**[摘要]**
    - 快速行为模型，覆盖写、擦、读。

19. **Design of practicable phase-change metadevices for near-infrared absorber and modulator applications** — Carrillo, …, Bhaskaran, Wright, *Opt. Express* 24, 13563 (2016)。Exeter 仓库 [ore.exeter.ac.uk/10871/22172](https://ore.exeter.ac.uk/repository/handle/10871/22172)。**[摘要]**
    - GST 金属-介质-金属吸收器，含电热与相变仿真及原位电切换。**未能核实**是否讨论部分非晶化的形状。

---

## 2. 部分晶化 PCM 的薄膜光学与读出（问题 2）

20. **A simple method for programming and analyzing multilevel crystallization states in phase-change materials thin films** — Taute, …, Cueff，arXiv [2306.17631](https://arxiv.org/abs/2306.17631)（2023；正式发表版本未核实）。**[全文]**
    - 100 nm GST/Si 的反射率同时受厚度收缩（约 20%）和折射率变化影响。作者选 PCM 强吸收的波长（< 500 nm），让反射只对折射率敏感；中间态用 Bruggeman EMT。编程方法是恒温"时间-晶化"加实时光学监测，在 GST 和 180 nm Sb2S3 中写入十几个态，作者称之为 model-free 编程。
    - 和我们"1550 nm 读出不单调"是同一个问题的另一面：他们靠选波长绕开干涉，但没有考虑纵向分层。

21. **Electrically reconfigurable phase-change transmissive metasurface** — Popescu et al., *Adv. Mater.* (2024)。DOI [10.1002/adma.202400627](https://doi.org/10.1002/adma.202400627)；arXiv [2312.10468](https://arxiv.org/abs/2312.10468)。**[全文，关键词检索]**
    - 370 nm GSST 在掺杂 Si 加热器上；中间晶化态的折射率用插值。热梯度和沉积造成的厚度方向组分梯度，使各深度的切换温度不同。我们说"Hu 组像素处于最差区间"时，引用的 370 nm 就是这篇。

22. **An optoelectronic framework enabled by low-dimensional phase-change films** — Hosseini, Wright, Bhaskaran, *Nature* 511, 206 (2014)。DOI [10.1038/nature13487](https://doi.org/10.1038/nature13487)。**[未在本次检索中重读；背景]**
    - 超薄 GST 在 ITO/GST/ITO/金属叠层中的薄膜干涉显色，是"PCM 状态 + 薄膜干涉读出"的经典出发点。

另外，Garud 2024（第 26 条）用 SWIR 相机（600–1700 nm，800 nm 长通）读 180 nm GSST 像素的反射对比度。这就是我们所说的"相机波段读出"。

**问题 2 小结：**
- 没有找到"R 随晶相分数 X 不单调（先升后降），因此单波长读出不唯一"的明确论述，也没有找到用多波长读出去解这种歧义的 PCM 工作。
- 已有的相关点：Taute 指出厚度收缩与折射率耦合，靠选波长规避；Gao 指出双层模型优于 EMT。
- 我们"70% 器件 R(X) 先升后降、两点线性估计在 66–93% 的部分态上误差 > 0.1"这类统计结论，在文献中没有找到对应物。

---

## 3. 闭环 / program-and-verify / 模型化多级编程（问题 3）

### 3a. 光子 PCM

23. **NEO-PGA: Nonvolatile electro-optically programmable gate array** — R. Chen, Tang, Dutta, Tara, Ye, Fang, Majumdar，arXiv [2506.18592](https://arxiv.org/abs/2506.18592)；已发表于 *Science Advances*，DOI [10.1126/sciadv.aea9383](https://doi.org/10.1126/sciadv.aea9383)（卷期未核实）。**[全文：arXiv 版]**
    - 器件：约 10 nm Sb2Se3，Si 脊波导，PIN 加热器。
    - 算法（SI S5）：测输出；高于目标就发非晶化脉冲，低于目标就发晶化脉冲；位移不够就升压，过冲就降压；设最大迭代次数。
    - 结果：-15 dB 目标误差约 0.1%，开环约 3.1%。
    - **纯启发式**：没有模型，没有器件参数推断，没有报告每级平均脉冲数（只能从图上读）。这是 A 最直接的光子基线。

24. **Non-volatile electrically programmable integrated photonics with a 5-bit operation**（R. Chen 2023，同第 3 条）。
    - 细调阶段监测透射，并动态调整脉冲的个数、幅度和宽度；作者称"动态控制对抑制电控 PCM 的随机性是必要的"。每级的脉冲数在 SI Table 2 中，**未核实**。

25. **Fast and reliable storage using a 5 bit, nonvolatile photonic memory cell** — X. Li, Youngblood, Ríos, Cheng, Wright, Pernice, Bhaskaran, *Optica* 6, 1 (2019)。DOI [10.1364/OPTICA.6.000001](https://doi.org/10.1364/OPTICA.6.000001)。**[摘要]**
    - 单个脉冲、与历史无关地写入 34 级；熔化区面积与晶相分数成反比。这是"开环、靠脉冲设计实现确定性"的代表，可作"每级脉冲数"的下界参照。

26. **Robust electrothermal switching of optical phase change materials through computer-aided adaptive pulse optimization** — Garud, Aryana, Popescu, Gu, Hu, Vitale, Sharma, Richardson, Kim, *phys. status solidi RRL* (2024)。DOI [10.1002/pssr.202400177](https://doi.org/10.1002/pssr.202400177)；arXiv [2404.14220](https://arxiv.org/abs/2404.14220)。**[全文]**
    - 器件：180 nm GSST 像素，掺杂 Si 加热器，SWIR 相机读反射。
    - 方法：每 14 次切换用线性回归看反射趋势，每次调电压 0.25 V，并监测"健康像素数"。
    - 目标是全切换的寿命和对比度（最多 1.3 万次以上），**不涉及多级**，也没有物理或学习模型。

27. **Miniature Multilevel Optical Memristive Switch Using Phase Change Material** — H. Zhang, L. Zhou, …, *ACS Photonics* 6, 2205 (2019)。arXiv [1905.03163](https://arxiv.org/abs/1905.03163)。**[全文，关键词检索]**
    - 靠数弱擦除脉冲做开环部分晶化：第 n 级用 5n 个脉冲。

28. Taute 2023（第 20 条）：恒温晶化加实时监测，到目标就停，属于"连续监测 + 停止"的 model-free 闭环。Wang 2021（第 16 条）：用物理模型**离线**设计脉冲，属于模型化但开环。

**本次检索中，PCM 光子学里没有找到任何"学习型代理模型 + 器件差异推断 + 在线选脉冲"的工作**，也没有找到 RL、MPC 或贝叶斯优化用于 PCM 光子脉冲设计的工作。唯一相近的 CAMEO（Nat. Commun. 2020）是用贝叶斯主动学习搜索**材料成分**，不是脉冲。

### 3b. 电子 PCM 存储器 / 忆阻器

29. **Programming algorithms for multilevel phase-change memory** — Papandreou, Pozidis, Pantazi, Sebastian, Breitwisch, Lam, Eleftheriou, ISCAS 2011。DOI [10.1109/ISCAS.2011.5937569](https://doi.org/10.1109/ISCAS.2011.5937569)；IBM 页面 [research.ibm.com](https://research.ibm.com/publications/programming-algorithms-for-multilevel-phase-change-memory)。**[摘要]**
    - 利用 PCM 编程特性的迭代 write-and-verify，提高级密度和对单元差异的鲁棒性，降低延迟和能耗。**未能核实**它是否对每个单元拟合编程曲线来算下一个脉冲。

30. **Optimised weight programming for analogue memory-based deep neural networks** — Mackin et al. (IBM), *Nat. Commun.* 13, 3765 (2022)。DOI [10.1038/s41467-022-31405-1](https://doi.org/10.1038/s41467-022-31405-1)。**[摘要]**
    - 基于器件模型离线优化编程策略，可适用于任意器件复杂度。

31. **Improved memristor control using device physics and deep reinforcement learning**（"Probe-then-Program"）— M. J. Yang et al., IEEE AICAS 2025。IEEE Xplore [11173161](https://ieeexplore.ieee.org/abstract/document/11173161/)。**[仅检索摘要片段；IEEE 页面拒绝抓取]**
    - 先用顺序贝叶斯推断估计物理忆阻器模型的参数分布，再在该模型上训练 PPO 智能体生成写脉冲；在 4k 忆阻交叉阵列上验证，多级编程的调谐序列比 write-and-verify 显著缩短。
    - **这是与 A 方法论最接近的先例**（"推断器件参数 + 模型选脉冲"），但器件是忆阻器，不是 PCM 光子。

32. **Digital Twin-Enabled Sim-to-Real Reinforcement Learning for Linear and Multi-Level Analog Memristor Programming** — Diao, Tohei, Sakai，arXiv [2611.36947](https://arxiv.org/abs/2611.36947)（2026-11）。**[摘要]**
    - 用物理数字孪生预训练 RL，再在硬件上微调，器件为四端 TiO2-x 忆阻器。平均 45 个脉冲写 32 级，比校准的前馈脉冲方案快约 13 倍。

33. **Accurate deep neural network inference using computational phase-change memory** — Joshi et al., *Nat. Commun.* 11, 2473 (2020)。DOI [10.1038/s41467-020-16108-9](https://doi.org/10.1038/s41467-020-16108-9)。**[未在本次检索中重读]**
    - IBM 的 PCM 迭代编程用于 DNN 推理，是 write-verify 的背景文献。

---

## 4. 期刊定位（问题 4）

| 最接近的工作 | 期刊 | 类型 |
|---|---|---|
| Sun 2025 热点工程；Chen 2023 5-bit | Nat. Commun. | 实验 |
| Zhang 2021 GSST 超表面 | Nat. Nanotechnol. | 实验 + FEM |
| NEO-PGA | Sci. Adv. | 实验 |
| Bentata 2025；Popescu 2024 | Adv. Mater. | 实验 |
| Gao 2021 双层模型 | Adv. Funct. Mater. | 实验 + 光学拟合 |
| Wredh 2024；Popescu 2025 失效机理 | Adv. Opt. Mater. | 实验 + 模型 |
| Aryana 2023 | Small | 以建模为主，有实验校准 |
| Wang 2021 GCA 多级 | npj Comput. Mater. | 建模为主，有实验验证 |
| Chen 2024 分段 | npj Nanophotonics | 实验 |
| Meng 2023 | Light Sci. Appl. | 实验 |
| Ríos 2022 | PhotoniX | 实验 |
| Ríos 2021 石墨烯 | Adv. Photonics Res. | 实验 + 仿真 |
| Zhang 2019；Blundell 2025 | ACS Photonics | 实验 |
| Garud 2024 | pss RRL | 实验 |
| Yang 2025（忆阻器 RL） | IEEE AICAS（会议） | 实验 + 模型 |

**纯仿真 PCM 光子论文能到达的期刊（校准用）：**
- *Nanophotonics*：Teo et al., **Programmable chalcogenide-based all-optical deep neural networks**, 11, 4073 (2022)，DOI [10.1515/nanoph-2022-0099](https://doi.org/10.1515/nanoph-2022-0099)，纯仿真。**[摘要]**
- *ACS Appl. Mater. Interfaces*：Zheng 2020（第 13 条），纯仿真。
- *APL Materials*：Carrillo 2019（第 18 条），行为建模。
- *Optics Express*：Erickson, …, Youngblood, **Designing fast and efficient electrically driven phase change photonics using foundry compatible waveguide-integrated microheaters**, 30(8), 13673 (2022)，DOI [10.1364/OE.446984](https://doi.org/10.1364/OE.446984)，多物理场仿真设计。**[摘要片段]**
- *npj Comput. Mater.*（Wang 2021）和 *Small*（Aryana 2023）：以建模为主，但都配有实验校准或验证。
- 本次检索**没有**在 Nat. Commun.、Nat. Nanotechnol. 或 Sci. Adv. 中找到纯仿真的 PCM 光子论文。也**没有专门检索** *Phys. Rev. Applied* 中的 PCM 仿真论文（一次泛搜未命中）。

**建议：**
- 纯仿真的 A+B：现实目标是 *ACS Photonics*、*Nanophotonics*、*Phys. Rev. Applied*、*npj Comput. Mater.*；*Adv. Opt. Mater.* 通常希望有实验。
- 若加入少量实验，例如部分 RESET 后 GSST 的截面 TEM，或薄膜与厚膜的 R–V 曲线显示非单调，*Nat. Commun.*、*Light Sci. Appl.*、*Adv. Mater.* 才比较现实。

---

## 5. 判定

### Claim B（部分态几何决定可读性与可编程性）：**部分已知**

**已知：**
1. 中间态可以是"空间局域畴"或"弥散晶/非晶混合"（Zhang 2021 明确对比）。
2. 横向确定性畴或分段比依赖成核的部分晶化更可重复（Ríos 2022；Sun 2025；Chen 2024；Meng 2023；Bentata 2025）。截面非均匀非晶化会使级间距极不均匀，横向渐进则能改善（Dwivedi 2025，纯仿真预印本）。
3. 厚 GSST 在厚度方向有温度梯度，会不完全非晶化（Aryana 2023；Zheng 2020；Ríos 2021 指出约 5 µs 长脉冲才能让上下一致；Chen 2023 推测长慢脉冲能降低垂直梯度）。STEM 已看到 180 nm GSST 部分非晶化后顶部残留晶体（Popescu 2025）。
4. 激光部分非晶化的中间态更适合用双层模型而不是 EMT（Gao 2021）；也有人用"非晶化深度 / 膜厚"建模（Soref 2024）。
5. 薄膜反射读出受干涉和厚度收缩干扰，可以靠选波长规避（Taute 2023）。

**仍然新的（就本次检索而言）：**
1. 电热**底部**加热（脉宽控制，或 2 µs 幅度控制）产生**埋层非晶**，使 R(X) 在 1550 nm 不单调（先升后降），并给出两点线性 X 估计误差的统计。
2. 膜厚 × 脉冲模式的几何相图：< 100 nm 薄膜加 20 µs 准稳态幅度控制得到横向条带、面积加权线性读出（误差降到 11%）；200–400 nm 厚膜即使用长脉冲也保持分层。由此得出设计规则：多级应采用薄膜 + 能形成横向畴的脉冲。
3. 由此推出：Hu 组 180–370 nm 像素用相机波段读出，正处于最差区间。

**措辞建议：**不要说"首次指出部分态的空间分布很重要"，因为 Zhang 2021、Gao 2021、Sun 2025、Dwivedi 2025 都已触及。应说"首次把 几何 → 读出单调性/唯一性 → 膜厚与脉冲设计规则 串成一条定量链条，并针对自由空间反射或相机读出"。

### Claim A（学习代理模型 + 潜在材料码 + 贝叶斯重加权的闭环编程）：**在 PCM 光子学中，就目前检索而言是新的；在更广的存储器编程领域部分已知**

**已知：**
- PCM 光子学的闭环 program-and-verify 都是启发式的（NEO-PGA；Chen 2023；Garud 2024；Taute 2023 的监测-停止）。
- 物理模型只用于**离线开环**脉冲设计（Wang 2021）。
- 电子 PCM 早有迭代 write-verify（Papandreou 2011）和基于模型的编程策略优化（Mackin 2022）。
- 忆阻器中"贝叶斯推断器件物理参数 + RL 生成写脉冲"已有（Yang, AICAS 2025），数字孪生 RL 也有（Diao 2026）。

**新的：**
- 在 PCM 光子学中，首次在线用低维潜在码表示器件差异并做贝叶斯推断，再由学习型代理模型选下一个脉冲。
- 与 bisection 对比（2.5 对 4.2 个脉冲），并与物理代理模型对比。

**风险：**
- 增益幅度中等（约 1.7 倍）。
- 必须加入 NEO-PGA 式启发式基线，并在相关工作中讨论 Probe-then-Program，否则审稿人会认为只是"把忆阻器方法搬到 PCM"。
- 需要说明为什么必须用潜在码，而不能直接用 Aryana 式物理模型加参数拟合。

---

## 6. 必须引用的 3–5 篇最接近工作

1. **Sun et al., Nat. Commun. 16, 4291 (2025)** — 横向确定性非晶畴用于多级，是 B 的直接对照。[DOI](https://doi.org/10.1038/s41467-025-59399-6)
2. **Gao et al., Adv. Funct. Mater. 31, 2103327 (2021)** — 双层模型优于 EMT，是"分层部分态"的光学先例。[DOI](https://doi.org/10.1002/adfm.202103327)
3. **Aryana et al., Small 19, 2304145 (2023)** 与 **Popescu et al., Adv. Opt. Mater. 13, 2402751 (2025)** — 同平台的厚度方向梯度、不完全非晶化和截面 STEM 证据。[DOI](https://doi.org/10.1002/smll.202304145)，[DOI](https://doi.org/10.1002/adom.202402751)
4. **Zhang et al., Nat. Nanotechnol. 16, 661 (2021)** — EMT 型（弥散）与局域型中间态的对比。[DOI](https://doi.org/10.1038/s41565-021-00881-9)
5. **Chen et al., NEO-PGA（Sci. Adv.；arXiv 2506.18592）** 加 **Yang et al., AICAS 2025（Probe-then-Program）** — A 的光子启发式基线和忆阻器中的模型化先例。[arXiv](https://arxiv.org/abs/2506.18592)，[IEEE](https://ieeexplore.ieee.org/abstract/document/11173161/)

建议补充引用：Dwivedi et al. arXiv 2512.18800（截面几何 → 级间距，思路最像 B）；Ríos et al. Adv. Photonics Res. 2021（长脉冲使厚度方向均匀）；Taute et al. arXiv 2306.17631（读出波长与 EMT）。

---

## 7. 与文献冲突或风险较大的地方（写论文前必须处理）

1. **厚膜在长脉冲下是否真的分层？**Hu 组自己的 FEM 给出：250 nm GSST 在 5 µs 时厚度方向温差约 4 K（Zhang 2021）；180 nm 在 15 µs 时约 1 K（Popescu 2025）。而我们用来验证的 Aryana 2023 给出约 104 K（取决于液相热导率和潜热的处理）。我们"200–400 nm 用 20 µs 脉冲仍然分层"的结论，必须说清分层来自哪个物理量（液相热导率？熔化潜热吸收？加热器尺寸？），并展示对这些参数的敏感性。否则同平台的审稿人会直接质疑。
2. **循环后的组分偏析。**Popescu 2025 的 STEM 显示：循环约 2500 次后，部分非晶化表现为随机弥散的两相（更接近 EMT），原因是非一致熔化。我们的模型（纯热学、成分均匀）描述的是"新鲜器件"，应在讨论中明确这一适用范围。
3. **"长脉冲更好"已有人提过**（Ríos 2021；Chen 2023 的推测）。我们的增量是定量的膜厚阈值和读出误差，而不是"长脉冲"本身。
4. **A 的对照组。**NEO-PGA 和 Probe-then-Program 是审稿人必提的两篇，需要正面比较或讨论。

---

## 8. 未能核实的内容（付费墙、只有摘要、或只有二手信息）

- Gao 2021（AFM）：只读到机构库摘要，**未见全文**，不知道它是否讨论了非单调或读出歧义。正式写作前务必拿到全文。
- C. Zhang 2023（AOM，In2O3/GST 分段）：只从 Sun 2025 的参考文献得知。
- Carrillo 2016（Opt. Express）：只有摘要，未确认是否讨论部分非晶化的形状。
- Papandreou 2011：只有摘要，未确认算法是否基于单元模型。
- Yang 2025（AICAS）：IEEE 页面拒绝抓取，只有检索摘要片段（作者和会议名来自 MDPI Electronics 15, 4892 的参考文献列表）。
- NEO-PGA 的 Sci. Adv. 卷期和年份；Taute 2023 与 Soref 2024 的正式发表期刊；Chen 2023 每级的脉冲数（在 SI 中）。
- Hosseini 2014、Joshi 2020：本次没有重读，依据既有认识列出。
- Meng 2023、Bentata 2025、Li 2019、Chen 2024 npj：只读到摘要。
- 没有专门检索光盘时代（DVD-RW）的"标记面积 / 深度"多级记录文献；那里可能也有"分层与面积调制"的讨论。
