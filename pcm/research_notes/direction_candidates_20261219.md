# 新方向候选（2026-12-19，热串扰写入方向停掉之后）

**用户否决（同日）**：方向要建立在 CasRNN（时域预测）上，下面这些都没用到它。CasRNN 方向的讨论见 `utils/results/mpm_baseline.md` 和会话记录。

## 两位 PI 现在在做什么（有来源）
- **Yongmin Liu**：NSF "Design and Realization of Multiplexed Meta-Optical Neural Networks"（约 46.8 万美元，2025-10），做波长 + 偏振复用的超表面光学神经网络，第三个方向是生成式 meta-ONN 用于光学加密。另一项 NSF 是 "Pushing the Multiplexing Limit in Metasurfaces via Physics-Informed and Data-Driven Approaches"。近期论文是偏振编码的 lenticular 纳米打印（Adv. Funct. Mater.）。
  - https://coe.northeastern.edu/news/revolutionizing-computing-with-meta-onns
  - https://coe.northeastern.edu/news-events/news/faculty-related-news/?facid=100
- **Juejun Hu**：2026 年有像素级寻址的二维中红外超表面 SLM，掺杂 Si 微加热器设计（短脉冲做多级、能耗约低 13 倍），纳米结构化提高耐久（与 UW 合作，Adv. Mater. 2026），以及综述 "The changing face of phase change photonics"（全文 2027-06 才公开）。
  - https://mrl.mit.edu/node/414 ， https://mrl.mit.edu/node/395 ， https://mrl.mit.edu/node/405
  - Shalaginov et al., Nat. Commun. 2021（可重构金属透镜）原文说设计"可以直接推广到两个以上光学状态，比如利用中间态"，但没有做。

## 查过、已经有人做的
- 双态 × 偏振复用：Xie, Rui, Rho 等，Nanophotonics 2025（doi 10.1515/nanoph-2025-0403），单层达到 3 偏振通道 × 2 态 = 6 个独立相位函数，作者称之为理论上限。之前已有 GSST 三通道金属透镜、Sb2S3 四通道全息。
- PCM 可重构计算光谱仪：arXiv 2510.21924（GSST，超表面几何、编码和重建网络端到端联合优化）；TU Delft 论文；Bui et al. 2025（N 个结晶态时分复用）。
- PCM 衍射神经网络：Sb2Se3 数字 D2NN（arXiv 2305.11196），激光写入可擦写 Sb2Se3 片上 D2NN（arXiv 2411.05723），PCM 异质叠层 D2NN（arXiv 2408.01404），Sb2Se3 非局域多任务图像处理（Light Sci. Appl. 2025）。
- 固定层 + 可训练层的 D2NN："乐高"式补层（Ozcan 组专利），物理可组合混合 DONN（arXiv 2411.05748）。没找到"少量可编程像素做适配器"的工作。
- 多级态复用：Sb2S3 三个结晶度下的彩色全息（Photonics Research 2024，激光切换）；UW 螺旋度相关变焦透镜，焦距随结晶度连续变化，但只有双焦点。检索层面没找到用多个中间态复用两个以上独立功能的器件。
- 光学 PUF：PCM 忆阻 PUF（Adv. Sci. 2022，电子器件）；VO2 + TiO2 可重构散斑 PUF（2022）；随机等离激元超表面 PUF（arXiv 2603.18518，不是 PCM）。没找到基于 PCM 随机结晶的超表面 PUF。

## 候选
1. **状态维度的复用上限（推荐）**：一个电极、N>2 个独立光学功能。问题是单个或多个 GSST 原子组成的超胞，在 N 个结晶态下的相位能否独立取值（覆盖 N 维相位环面），以及真实的电热部分态（分层、横向不均匀、器件间差异）会把这个数降到多少。对 Hu 是他们 2021 年提出但没做的器件功能；对 Liu 是他资助课题的"复用上限"在可重构维度上的版本。已有的部分态形状和闭环编程结果在这里是手段，不是贡献。
2. **少量 PCM 像素当适配器的 meta-ONN**：固定的高容量静态超表面加 K 个电寻址二值 PCM 像素，元学习让骨干网络"可被少量像素改造"。对应 Liu 的 meta-ONN 和 Hu 的寻址瓶颈；我们的 PCM 仿真器基本用不上，任务容易显得像玩具。
3. （降级）**PCM 随机结晶做可擦写光学密钥**：对应 Liu 的加密方向，但熵的结论取决于没有验证过的成核模型。

## 候选 1 的可行性检查（约 1–2 周）
- 工具：pytorch 环境里已有 grcwa（RCWA），像素库计算不用排 Lumerical。
- 第 1 步：GSST 柱（中红外 5.2 µm，对齐 Hu 的金属透镜）在 X = 0, 1/3, 2/3, 1 下的透射相位和振幅，用两种部分态模型：均匀有效介质，以及从加热器一侧长起的竖直双层。统计单柱、双柱、三柱超胞对 N 维相位环面的覆盖率。
- 第 2 步：用像素库设计 3–4 焦点透镜或 3–4 幅全息，算效率和通道间串扰。
- 第 3 步：用 pcm_sim / pcm_array 给出一个加热器在整个孔径上实际写出的部分态（分层、边缘与中心差异、器件间差异），重算性能，看闭环光学反馈能否补回来。
- 继续的条件：在真实部分态下有 ≥3 个独立状态通道，效率和串扰可接受。否则停。
