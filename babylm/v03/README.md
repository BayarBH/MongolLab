# MongolBabyLM V0.3
[Colab 预训练](https://colab.research.google.com/github/BayarBH/MongolLab/blob/main/babylm/v03/MongolBabyLM-03.ipynb) · [MongolHub](https://mongolhub.bayar176.chatgpt.site/#/babylm) · [评测协议、百科来源和许可](../v02/README.md) · [基础语料署名与许可](../README.md)

原 10M 加入 1,000,891 词传统蒙古文、165,668 词布里亚特语和 15,493 词卡尔梅克语。只用训练分区，排除与固定评测分区有连续九个空格分隔单位重合的候选及部分重复文档。另为人工评测预留每种文字 12 个提示。自动筛查不能排除所有近重复或误分类。压缩清单仅含来源行号或文章 ID、词数和哈希。上游内容的署名及许可沿用链接中的说明。

固定词表和模型结构，随机种子 176，三轮独立洗牌，训练期间不使用测试分数选轮次。使用与 V0.2 相同的测试集。V0.3 同时改变语料和训练轮数，不能单独归因于某一种变化。独立研究实验，未参加官方 BabyLM 排名。

### GPU results

[MongolHub 模型包与排行榜](https://mongolhub.bayar176.chatgpt.site/#/babylm) · [Colab 微调](https://colab.research.google.com/github/BayarBH/MongolLab/blob/main/babylm/v03/FineTune-03.ipynb) · [人工评审规范](REVIEW.md) · [下载评测成绩](leaderboard.json)

Tesla T4 从随机初始化训练三轮，共 8,070 步，66,094,380 个预测位置。沿用 MongolBabyBench 0.2。没有使用评测成绩选择轮次。

| 测试 | 结果 |
|---|---:|
| 主测试集 PPL | 26.75 |
| 布里亚特语 PPL | 25.69 |
| 卡尔梅克语 PPL | 30.38 |
| Swap-1000 语序偏好 | 87.60% |

标准 GPT-2 导出使用零偏置兼容原实现，参数总量从 15,004,416 变为 15,031,040。模型包内文件的校验值见 [hf-checksums.json](hf-checksums.json)。微调笔记本默认用三个示例短句验证流程，设置 USE_MY_TEXT=True 可使用自有语料。模型未经指令微调。人工评审结果待收集。
