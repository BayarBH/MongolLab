# MongolBabyLM V0.3
[Colab 预训练](https://colab.research.google.com/github/BayarBH/MongolLab/blob/main/babylm/v03/MongolBabyLM-03.ipynb) · [MongolHub](https://mongolhub.bayar176.chatgpt.site/#/babylm) · [评测协议、百科来源和许可](../v02/README.md) · [基础语料署名与许可](../README.md)

原 10M 加入 1,000,891 词传统蒙古文、165,668 词布里亚特语和 15,493 词卡尔梅克语。只用训练分区，排除与固定评测分区有连续九个空格分隔单位重合的候选及部分重复文档。另为人工评测预留每种文字 12 个提示。自动筛查不能排除所有近重复或误分类。压缩清单仅含来源行号或文章 ID、词数和哈希。上游内容的署名及许可沿用链接中的说明。

固定词表和模型结构，随机种子 176，三轮独立洗牌，训练期间不使用测试分数选轮次。使用与 V0.2 相同的测试集。V0.3 同时改变语料和训练轮数，不能单独归因于某一种变化。独立研究实验，未参加官方 BabyLM 排名。
