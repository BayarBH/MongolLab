# MongolBabyLM 0.2 · MongolBabyBench

[打开 GPU 实验](https://colab.research.google.com/github/BayarBH/MongolLab/blob/main/babylm/v02/MongolBabyLM-02.ipynb) · [查看排行榜](https://mongolhub.bayar176.chatgpt.site/#/babylm) · [原三档数据与来源](../README.md)

主实验固定 1M、5M、10M 三个嵌套训练档，禁止把三档合并为一份。每档分别从同一随机种子 176 开始训练，模型为 15,004,416 参数、8 层、6 头、128 词元上下文的因果 Transformer。每轮随机打乱训练块，每批 64 块，最后一块只计真实位置。完整训练一轮，覆盖词元流所有相邻预测位置。GPU 支持 BF16 时采用 BF16，否则采用 FP16 和动态损失缩放。训练集、词表和测试集均固定。实验借鉴 [BabyLM](https://babylm.github.io/)，未参加官方排名。

在 Colab 选择 GPU 并运行全部单元。无需提供访问密钥，也不自动挂载云盘或发布文件。运行时须能访问 GitHub 和 Hugging Face。需要约 450 MiB 的源下载和约 2 GiB 工作空间。每 200 步在当前运行时保留断点，重启同一单元可续训。运行时被回收会丢失其临时数据。请在结束前下载 MongolBabyLM-v02-GPU.zip。权重和成绩文件分别存于各档目录和 scores.json。用 verify.py 检查报告中训练量、数据哈希、参数和指标关系。检查只能证明格式与数字一致，发布还需确认运行记录。

### 评测协议

- 主榜以原 30,000 词测试集的逐词元困惑度升序排列，共 78 篇、69,042 个预测目标。文档分别计算，每 128 个预测目标重置上下文，尾块补零，忽略填充，包含 EOS。按总负对数似然除以总预测目标数再取指数。
- 两个额外测试集从新增文章按文章 ID 的固定哈希划出约五分之一。布里亚特语 313 篇，卡尔梅克语 44 篇。它们只用于评测。该测试与训练扩充集同源，不能代表跨领域泛化。
- Swap-1000 从三个测试来源按固定顺序选择 400、350、250 段各含 12 个空格分隔单位的文本。交换内部两个词，要求分词后长度不变。模型给原序列更高概率计 1 分，平局计半分。它检测局部语序偏好，未经过母语者语法标注。错误排列仍可能合乎语法。
- 统计对照使用三元语法和 Witten–Bell 插值，一元分布加 0.1 平滑。各档独立统计全量文档内预测事件，保存 counts.npz。附加的 10M+ 对照只向 10M 中加入两个新增训练分区。新增语料为独立扩充资源，未改变三档原始输入。单次测量没有置信区间。
- 排名仅比较同类模型。脚本运行检查、未完成训练和缺少测试结果的记录均不参与排名。leaderboard.json 是当前发布快照，neural 数组为空时尚未发布神经网络成绩。

### 新增来源与处理

布里亚特语源自 [Buryat Wikipedia contributors, omarkamali/wikipedia-monthly 20250801](https://huggingface.co/datasets/omarkamali/wikipedia-monthly/tree/155cc6a7906ee0cfa0e4f80ad5dd77630e29720c/20250801/bxr/full)，按数据卡 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) 保留署名和相同方式共享。卡尔梅克语源自 [Kalmyk Wikipedia contributors, Wikimedia 20231101.xal](https://huggingface.co/datasets/wikimedia/wikipedia/tree/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101.xal)，按数据卡 [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) 处理。每条保留文章 ID、原页 URL 与许可标记。复用时保留作者署名、原页历史、同一许可及修改说明。

对固定版本原文件独立核验，排除已使用的 649 个布里亚特语百科 ID，按字符占比和特征字母筛选段落，剔除常见标记、疑似联系方式和重复行。检查文档指纹和九词片段交叠。卡尔梅克语此次增加的是句段，原词典保留。筛查并非人工逐篇确权或语言鉴定。原工坊数据、原待审标记没有改动。

### 本地复现

在本目录用 Python 3.12、PyTorch 2.8、tokenizers 0.22.2、numpy、pyarrow、safetensors 运行。完整本地包假定原版数据位于同级 MongolBabyLM-v0.1。也可使用同仓库 babylm/rebuild.py 分别重建三个档位。expand.py 会重建新增训练与独立评测文件。

```sh
python expand.py
python ngram.py
python bench.py
python augmented.py
python formal.py --data ../MongolBabyLM-v0.1 --extra expanded --destination neural
python verify.py neural/scores.json ../MongolBabyLM-v0.1
```

在 GPU 内存不足时可做小批次调试，主榜固定批次为 64。调试请使用 --quick --batch 2，与正式结果隔离。CPU 完整训练较慢。复现时以数据哈希和模型设置为准，不同硬件可能产生数值差异。

