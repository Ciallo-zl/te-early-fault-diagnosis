# 故障发生后，需要观察多久？

张龙　2024040280　智能2401　北京化工大学机器学习实验

## 获取完整实验

直接阅读 [PDF 报告](TE_Report.pdf) 或下载 [Word 报告](TE_Report.docx)。[v1.0.0 发布页](https://github.com/Ciallo-zl/te-early-fault-diagnosis/releases/tag/v1.0.0) 提供两份压缩包。TE-coursework.zip 是可以直接解压复核的作业包，TE-original-parquet.zip 为预处理前的完整原始四表。两份压缩包的文件指纹见 [归档清单](ARCHIVES.sha256)。

通过 Git 获取仓库时，三个 NPZ 数据文件使用 Git LFS。网页自动生成的源码 ZIP 可能只包含数据指针。需要脱离 Git 使用时，可下载发布页的 TE-coursework.zip。

```text
git lfs install
git clone https://github.com/Ciallo-zl/te-early-fault-diagnosis.git
cd te-early-fault-diagnosis
git lfs pull
python run.py verify
```

![观测时长对分类准确率及错误来源的影响](figures/01_error.png)

先看 `TE_Report.docx` 或同名 PDF。报告第 2、3 节覆盖经典分类和无监督学习，第 3 至 8 节包含深度方法、消融、误差分析和延迟决策。所有实验使用 TE 工况分类。图中时间为故障注入后的观测时长。

## 从已保存的结果复核

解压后在包含 run.py 的目录运行。Python 3.12。仅复核保存的测试预测和数据指纹时只需 NumPy。完整环境版本列在 requirements.txt。GPU 实验使用 PyTorch 2.11.0+cu128。CPU 可用，耗时与浮点取舍可能不同。

```text
python -m pip install numpy
python run.py verify
```

完整依赖和其他入口如下。每条入口可以独立运行。训练使用本地切片，无需联网下载数据。

```text
python -m pip install -r requirements.txt
python run.py weights
python run.py tables --out recheck
python run.py train --out retrain
```

- verify 检查三个数据数组的 SHA-256，按保存的 103 组预测重算准确率和宏 F1，检查网络选轮与最大概率延后规则。
- weights 增加 85 组权重的测试推理，逐个对照 892,500 个预测标签。原设备复核结果为零差异。跨设备极少数并列分数可能出现数值差异。
- tables 在新目录复制输入与缓存，重新计算相同记录上限、主要表格、配对区间、逐类报告和图片。补充实验表沿用保存的输出。
- train 在新目录只复制数据和代码，依次运行全部实验与统计。为保护已有结果，输出目录必须尚未创建。参考实现维持固定种子，但不同硬件或库版本可能导致小幅变化。网络训练脚本会跳过已经完成的同名结果。
- 报告是对本次固定实验的解释。src/report.py 读取表格并包含本次结果的正文，重新训练后应核对正文数值，另存修订版。src/export.ps1 在装有 Word 的 Windows 下导出同名 PDF。运行实验不依赖 Office。

## 数据与划分

原始数据为 [Rieth 等的 TE 仿真数据](https://doi.org/10.7910/DVN/6C3JR1)。采用 [edmos07 的 Parquet 镜像](https://www.kaggle.com/datasets/edmos07/tennesseeeastmanprocessrieth-et-al-2017-parquet) 第 1 版。原四表共 15,330,000 个时刻。压缩包内包含实验实际用到的全部 21,000 条轨迹切片，未附未使用的时段。镜像包及四个表的 SHA-256、字段和样本边界见 data/source.json。未逐字节核对 Harvard 的 RData 原件。

文件 | 来源 | 轨迹数 | 原始采样点（含两端）
---|---|---:|---
data/train.npz | Training 分组训练 | 8,400 | 1–100
data/val.npz | Training 分组验证 | 2,100 | 1–100
data/test.npz | Testing 留出 | 10,500 | 141–240

每个 NPZ 包含 x、y、run、sample、channels。x 形状为轨迹数 × 100 × 52，float32。前 20 点是正常参照，其后选 5、10、20、40 或 80 点。y 为工况 0 至 20，0 表示正常。run 为原分区内的仿真编号。sample 和 channels 是各个样本共享的轴标签。批号、标签和采样序号不进入网络。所有阈值与超参数只按验证集选择。

如希望从完整镜像重建切片，请在单独的工作目录中保存原压缩包，安装 pyarrow 23.0.1，执行 `python src/prepare.py 原压缩包路径`。该命令会写入当前目录的 data。核对 source.json 中的 x_hash 后可用 run.py 重跑。分组与相同记录检验见 src/audit.py。

## 查阅代码与结果

- protocol.md 与 extension.md 记录实验设计和后续追加分析，均为本地记录。补充实验沿用同一测试集，不能作为独立验证。
- src/classic.py 完成六类监督模型、K-Means、训练集簇映射、验证集选优、调参与学习曲线。results/selection.json、search.csv、learning.csv、classic.npz 是对应输出。opt 表示验证选定的 LR，supp 是另做的幅值特征补验。确定性 LR 的多个种子键仅为兼容统一接口，统计只计一次。
- src/deep.py 与 extend.py 实现主实验及其他时长。base 为原始输入，A 为额外历史偏移，D 为额外差分，AD 为两者都用，swap 仅为错配负对照。models 内的权重与 results 内同名 NPZ 相配，名称由输入方案、采样点数和种子构成。history 按列为训练损失、训练准确率、验证损失、验证准确率和验证宏 F1。pred 和 prob 对应原测试轨迹顺序。
- src/evaluate.py 生成 summary.csv、metrics.csv、paired.csv、delay.csv 和 reports 内逐类报告。accuracy 行的汇总分写在 f1-score 列，详见 summary.csv 的独立 accuracy 列。指标以 0 至 1 记录，报告中乘 100。policy 表示按最大概率延后，观测点数随样本变化，所以 h 留空。每次配对抽取同一组测试批号。95% 区间均为条件于已训练模型的分位数区间。
- src/secondary.py、rules.py 和 supplement.py 处理跨时长差异、LR 延后、替代判据及扩展特征。results/interaction.csv、normal_ties.csv、lr_policy.json、rules.csv、supplement.csv 可分别核对。经典补验使用已查看过主结果的同一测试分区。
- src/figures.py 输出 21 张图，各含 PNG 和矢量 PDF 两种版本。CM_ 为各模型的行归一化混淆矩阵，AD 及其他多种子结果显示五个种子的均值。原始分数见 results/confusions.npz。
- 验证集宏 F1 是模型选择标准。报告没有使用实际报警时间、真实工厂运行记录或不同化工装置的外部数据。正常类召回率是重要限制。
