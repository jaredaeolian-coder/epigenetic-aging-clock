# 表观遗传衰老时钟 · GSE40279

用 DNA 甲基化预测生物学年龄：先复现三个经典时钟，再自建一个防数据泄露的 ElasticNet 时钟，最后讨论「时钟准 ≠ 临床可用」。零基础进入衰老研究的最小闭环项目。

## 数据与方法

- **数据**：[GSE40279](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE40279)（Hannum et al., *Mol Cell* 2013），656 名 19–101 岁全血样本，Illumina 450k，biolearn 过滤后 473,034 个 CpG，缺失率 0。
- **经典时钟**：[biolearn](https://bio-learn.github.io/) 调用 Horvathv1 / Hannum / PhenoAge。
- **自建时钟**：8:2 划分（seed 42）→ 均值填充与 Top-2000 皮尔逊相关筛选**只在训练集上拟合** → StandardScaler + ElasticNetCV。两个负控：乱序年龄（MAE 应回到均值基线）、全数据筛选泄露演示。
- **洞察**：5 折 OOF 预测算年龄加速（残差定义去除年龄依赖），按性别对比；ElasticNet / Ridge / LightGBM 同场竞技；Top 权重 CpG 用 Illumina 官方 manifest 注释基因。

## 核心结果

| 模型 | 测试 MAE（岁） | R² | 用位点数 |
| --- | --- | --- | --- |
| Horvathv1 | 4.77 | 0.816 | 353 |
| Hannum | 5.51 | 0.788 | 71 |
| PhenoAge* | 9.04 | 0.436 | 514 |
| **ElasticNet（自建）** | **3.46** | **0.916** | **971** |
| Ridge | 3.40 | 0.919 | 2000 |
| LightGBM | 4.37 | 0.874 | 1983 |

*PhenoAge 的训练目标是死亡风险而非实际年龄，MAE 偏大属预期。

- 乱序负控恶化到 MAE 13.6 岁（≈均值基线 13.4），证明学到的是真实年龄信号；泄露演示的乐观偏差在本强正则设置下仅 0.03 岁——泄露危害随模型容量增大而放大，纪律必须保留。
- Ridge 准 0.06 岁却要用 2 倍位点；ElasticNet 用一半位点拿到几乎同样的精度——**稀疏性就是检测成本**。LightGBM 反而更差：血液甲基化的衰老信号以线性为主。
- 年龄加速（残差）：男性平均比女性高 0.57 岁，Welch p=0.096 / MW p=0.049，只是弱证据，不作强结论。
- Top 权重位点落在 **KLF14**（代谢调控）、VGF、SCGN 等基因附近（[top_cpgs_annotated.csv](results/top_cpgs_annotated.csv)）。

![经典时钟](figures/classic_clocks_scatter.png)
![自建时钟](figures/own_clock_scatter.png)
![年龄加速](figures/age_acceleration_by_sex.png)
![模型对比](figures/model_comparison.png)

## 局限思考

时钟预测年龄准，不等于能判断一款抗衰药是否真延寿。要成为 FDA 认可的临床替代终点，必须证明「时钟的变化跟踪临床结局的变化」——这是当前行业最大的痛点。此外，横断面数据分不清队列效应；Hannum 在本数据集上有主场优势；独立队列的外部验证才是真正的考验。

## 运行

打开 [epigenetic_aging_clock.ipynb](epigenetic_aging_clock.ipynb)（已执行、含全部输出）：本地 Python 3.10+ 安装 biolearn、scikit-learn、lightgbm、matplotlib、pandas、scipy、joblib；Colab 补一行 !pip install biolearn。数据自动从 GEO 下载（约 1.2GB），无需 GPU，全程约 12 分钟。scripts/ 目录是各阶段对应脚本。

**许可**：Horvathv1 / PhenoAge 系数带 CLOCK Foundation 非商业使用限制；本项目仅用于学习与科研，数据来自公开 GEO。
