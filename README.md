# MongolLab · MongolHub V1.1

[蒙古语族数据实验室 / Interactive lab](https://mongolhub.bayar176.chatgpt.site/#/lab)

五个 CPU 实验均使用 Python 标准库。打开任一笔记本并选择「运行全部」，可以在文件栏下载 JSONL 结果。内置数据为公开字段的固定快照，不含账号或密钥。Google Colab 运行代码可能要求登录。也可以在本地 Jupyter 中运行。

All experiments use only the Python standard library. Run all cells in Colab or Jupyter. Data snapshots are embedded and results are saved as JSONL.

| Experiment | Colab | Dataset |
|---|---|---|
| 词表统计 · Profile | [Open](https://colab.research.google.com/github/BayarBH/MongolLab/blob/main/profile.ipynb) | [PanLex Buryat](https://huggingface.co/datasets/cointegrated/panlex-meanings) · CC0 |
| 清洗去重 · Clean | [Open](https://colab.research.google.com/github/BayarBH/MongolLab/blob/main/clean.ipynb) | [Greg Eck](https://github.com/suragch/mongolian-datasets/tree/master/eck) · CC0 |
| 词频 · Frequency | [Open](https://colab.research.google.com/github/BayarBH/MongolLab/blob/main/frequency.ipynb) | [UD Buryat BDT](https://universaldependencies.org/treebanks/bxr_bdt/index.html) · CC BY-SA 4.0 |
| 双文字词典 · Lookup | [Open](https://colab.research.google.com/github/BayarBH/MongolLab/blob/main/lookup.ipynb) | [Mazaalai](https://github.com/suragch/mongolian-datasets/tree/master/mazaalai) · CC0 |
| 分词训练 · BPE | [Open](https://colab.research.google.com/github/BayarBH/MongolLab/blob/main/bpe.ipynb) | [Mazaalai](https://github.com/suragch/mongolian-datasets/tree/master/mazaalai) · CC0 |

The frequency notebook contains sentence text, split labels and sentence IDs extracted from UD_Buryat-BDT. Elena Badmaeva and Francis M. Tyers, Dependency Treebank for Buryat (2017). That notebook is shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The other notebooks use selected CC0 data. See each notebook for versioned upstream file URLs.
