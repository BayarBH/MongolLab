# MongolBabyLM v0.1

[在 MongolHub 试用分词器](https://mongolhub.bayar176.chatgpt.site/#/babylm) · [BabyLM 方法参考](https://babylm.github.io/guidelines.html)

以传统蒙古文为主的小语料预训练实验。三个档位各自从随机权重开始。这里的“词”与模型 token 是两种计量单位。本项目没有参加官方评测。

| Colab | 训练词数 | 模型词元数 | 传统蒙古文 | 布里亚特语 | 卡尔梅克语词目 |
|---|---:|---:|---:|---:|---:|
| [1M](https://colab.research.google.com/github/BayarBH/MongolLab/blob/main/babylm/1M.ipynb) | 1,000,000 | 2,061,872 | 924,120 | 75,080 | 800 |
| [5M](https://colab.research.google.com/github/BayarBH/MongolLab/blob/main/babylm/5M.ipynb) | 5,000,000 | 9,787,186 | 4,886,204 | 112,196 | 1,600 |
| [10M](https://colab.research.google.com/github/BayarBH/MongolLab/blob/main/babylm/10M.ipynb) | 10,000,000 | 19,405,478 | 9,855,271 | 142,784 | 1,945 |

## 运行

从 1M 开始，在 Colab 选择 GPU 并运行全部单元格。首次获取上游数据约 55、231 或 439 MiB。要训练整轮，在配置中把 MAX_STEPS 设为 0。默认只做 40 步流程检查。EPOCHS 控制轮数，显存不足可减小 BATCH。验证后在文件栏下载结果 ZIP。运行时断开可能丢失未导出的权重。默认不评测测试集。

本地在本目录运行。使用 Python 3.12，先安装与设备匹配的 PyTorch，再安装 requirements.txt 中的依赖。

```bash
python -m pip install -r requirements.txt
python rebuild.py --size 1M
python train.py data --size 1M --max_steps 40 --save_to check
python train.py data --size 1M --max_steps 0 --epochs 1 --save_to full
python fit_tokenizer.py --folder data --dest retrained.json
```

本地完整包中的 .bin 和 tokenizer.json 在包根目录，直接执行 `python train.py . --size 1M --max_steps 40` 即可离线读取。输出模型采用 safetensors，指标见 metrics.json。重新加载时使用 train.MongolBabyLM、safetensors.torch.load_file 和同版 tokenizer.json。输出不包含优化器状态。

## 数据说明

软件包提供选择清单和哈希，公开仓库不托管训练原文。rebuild.py 按清单从固定版本读取数据，检查原件、文档及最终词元流的 SHA-256。来源不可用时使用本地完整包。data/summary.json 列出工坊候选数、筛选原因、词元数和校验值。selection.json.gz 中 index 各档记录的是**增量**，每行保存来源、位置、计词数、保留 Unicode 长度与正文哈希。1M 是 5M 的前缀，5M 是 10M 的前缀。训练时不要合并这三档。各档的混合比例不同，直接比较时存在语种比例和领域差异。

- **T001**　[CMLI-NLP，Mongolian Pretraining Dataset](https://huggingface.co/datasets/CMLI-NLP/Mongolian-pretrain-dataset/tree/7c2eca2414f4b39c02af0affd173ce856563c870)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。在固定文件从 0 字节起每隔 400,000,000 字节取一个 16 MiB 片段，共审查 31 段，跳过边界行。键格式为分段编号及行号。训练档位只取所需片段，抽样未覆盖全库。
- **BH006**　[Buryat Wikipedia contributors，Wikimedia 20231101.bxr](https://huggingface.co/datasets/wikimedia/wikipedia/tree/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101.bxr)。采用数据卡的 [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/)，修改后的百科部分继续适用同一许可。已清理标记、筛选文字并分组。参见 [按文章 ID 列出的署名及历史](WIKIPEDIA.md)。
- **KC006**　[Badma Ontaev，Kalmyk Hunspell](https://github.com/ontaev/kalmyk-hunspell/tree/92f10f374186899e658ef06fd823adae089efaee)，[BSD 3-Clause](LICENSE-KC006.txt)。按原词表行号提取斜杠前词目。只保留带特征字母的词形。每个词目单独加文档边界，不能用来估计卡尔梅克语句法能力。

只纳入上述三个来源。许可依据来自公开声明，未逐篇确权。五库的已知评测记录与待审核记录不作为训练输入。对补充抽样执行整篇规范化指纹比对，并通过五处九词窗口近似筛重。长文中包含的短评测片段和改写可能漏检。脚本检查目标文字比例、长数字、部分联系方式、重复和标记。语言纯度与敏感信息仍需人工抽检。达斡尔语和卫拉特语留待独立评估。

按 NFC 规范化，保留窄不换行空格、选择符和 MVS。按普通空格切分，含蒙古文字母区或西里尔文字区字符的单位计一词。末条按词界截断。验证和测试各 30,000 词，包含传统蒙古文和布里亚特语，单独隔离。此计数规则仅用于本实验。

## 模型与限制

4,096 词元的 ByteLevel BPE 仅在 1M 训练档学习。0、1、2、3 分别为 pad、bos、eos、unk。二进制为小端 uint16，每条记录添加 bos/eos。训练以连续 128 个词元组成块，块间重置上下文，文档边界不遮蔽注意力。随机种子 176。因果 Transformer 共 15,004,416 参数，8 层，6 头，384 维，前馈层 1,408 维，输入输出共享权重。AdamW 配合预热和余弦衰减。短跑指标只覆盖固定验证子集，不能代表完整性能。样本较少时，生成文本可能包含无效字节和重复。

English quick start: choose a Colab link above, select a GPU and run all cells. Default runs 40 steps. Set MAX_STEPS to 0 to train complete epochs. Use only one nested split per run. This is a traditional Mongolian dominant research experiment. It is not an official BabyLM submission.

