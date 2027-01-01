# MongolBabyLM V0.3
[Colab 预训练](https://colab.research.google.com/github/BayarBH/MongolLab/blob/main/babylm/v03/MongolBabyLM-03.ipynb) · [MongolHub](https://mongolhub.bayar176.chatgpt.site/#/babylm) · [评测协议、百科来源和许可](../v02/README.md) · [基础语料署名与许可](../README.md)

原 10M 加入 1,000,891 词传统蒙古文、165,668 词布里亚特语和 15,493 词卡尔梅克语。只用训练分区，排除与固定评测分区有连续九个空格分隔单位重合的候选及部分重复文档。另为人工评测预留每种文字 12 个提示。自动筛查不能排除所有近重复或误分类。压缩清单仅含来源行号或文章 ID、词数和哈希。上游内容的署名及许可沿用链接中的说明。

固定词表和模型结构，随机种子 176，三轮独立洗牌，训练期间不使用测试分数选轮次。使用与 V0.2 相同的测试集。V0.3 同时改变语料和训练轮数，不能单独归因于某一种变化。独立研究实验，未参加官方 BabyLM 排名。

### GPU results

[Hugging Face 模型与分词器](https://huggingface.co/bayaar/MongolBabyLM-15M-v0.3) · [下载权重](https://huggingface.co/bayaar/MongolBabyLM-15M-v0.3/resolve/16250ad642289ead0a3d9cf9a40064e8e36be063/model.safetensors?download=true) · [Colab 微调](https://colab.research.google.com/github/BayarBH/MongolLab/blob/main/babylm/v03/FineTune-03.ipynb) · [人工评审规范](REVIEW.md) · [下载评测成绩](leaderboard.json)

正式模型在 Tesla T4 上从随机初始化完成三轮训练，8,070 次更新，66,094,380 个预测位置。四项指标沿用 MongolBabyBench 0.2。没有使用评测成绩选择轮次。

| 测试 | 结果 |
|---|---:|
| 主测试集 PPL | 26.75 |
| 布里亚特语 PPL | 25.69 |
| 卡尔梅克语 PPL | 30.38 |
| Swap-1000 语序偏好 | 87.60% |

标准 GPT-2 导出使用零偏置兼容原实现，参数总量从 15,004,416 变为 15,031,040。[Hugging Face 的 6 个文件校验值](hf-runtime-checksums.json)与 [MongolHub 完整模型包的 10 个文件校验值](hf-checksums.json)可分别核对。微调笔记本默认只用三个示例短句验证流程，设置 USE_MY_TEXT=True 可使用自有语料。模型未经指令微调，可能出现重复、不完整的字符和事实性错误。人工评审结果待收集。

### 使用已发布的权重

[Colab 三种文字续写](https://colab.research.google.com/github/BayarBH/MongolLab/blob/main/babylm/v03/Run-03.ipynb) · [Colab 微调](https://colab.research.google.com/github/BayarBH/MongolLab/blob/main/babylm/v03/FineTune-03.ipynb) · [使用 MongolHub 镜像微调](https://colab.research.google.com/github/BayarBH/MongolLab/blob/main/babylm/v03/FineTune-MongolHub.ipynb)

两个 Hugging Face 笔记本固定到同一公开版本。加载时同时下载模型配置、权重和分词器。单独的权重文件不包含分词器。模型上下文为 128 个词元。训练语料以传统蒙古文为主，三种文字的覆盖量不均衡。未为权重另行指定通用许可。

```python
from transformers import AutoTokenizer, AutoModelForCausalLM
repo = "bayaar/MongolBabyLM-15M-v0.3"
revision = "16250ad642289ead0a3d9cf9a40064e8e36be063"
tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision, trust_remote_code=False)
model = AutoModelForCausalLM.from_pretrained(repo, revision=revision, trust_remote_code=False).eval()
```
