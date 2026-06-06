# Project 1 — 无损信源编码的设计与验证

> **题目要求**（来自课程幻灯片）
>
> *Design a kind of lossless source coding for text, program it and verify its
> coding efficiency. (Lossless compression)*
>
> 流程：原始文档 **D** → Compress → 压缩文档 **C** → Decompress → 重构文档 **D'**

本项目以 **Huffman 编码**作为主算法（最优前缀码），在字节级别实现一套
完整的无损压缩 / 解压 / 验证系统，并以 **Shannon-Fano** 编码作为对照组，
端到端验证 D == D'，并测算信源熵 H、平均码长 L、编码效率 η = H/L 等
信息论指标。

---

## 1. 目录结构

```
project1/
├── src/
│   ├── huffman.py        # Huffman 编/解码器（核心算法）
│   ├── shannon_fano.py   # Shannon-Fano 编/解码器（对比）
│   ├── extension.py      # k 阶扩展信源 Huffman（验证 Shannon 第一定理）
│   ├── metrics.py        # 熵 / 码长 / 效率 / 压缩率 / Kraft / 上下界
│   ├── bitio.py          # 位流打包 + .huff 容器格式
│   └── main.py           # CLI: compress / decompress / verify / benchmark / extension
├── samples/
│   ├── english.txt       # 自然英文段落
│   ├── chinese.txt       # 中文 + 英文混合（UTF-8）
│   ├── code.txt          # C 源代码
│   ├── repetitive.txt    # 高度重复文本（极低熵）
│   └── random_ascii.txt  # 伪随机 ASCII（高熵，接近压缩极限）
├── tests/
│   └── test_codec.py     # pytest 单元测试 (43 个用例)
├── output/               # 压缩文件、解压结果、PNG 图表
├── requirements.txt
├── .gitignore
└── README.md             # 本文件
```

---

## 2. 算法原理

### 2.1 Huffman 编码

核心思想：**频率高的符号给短码字，频率低的符号给长码字**，并保证整套
码字满足前缀条件（Prefix-Free / Instantaneous Code）。

构造过程：

1. 统计各字节符号 `x ∈ {0, 1, ..., 255}` 在文件中的频次 `f(x)`。
2. 把每个符号当作一棵叶子节点放入最小堆，键值为 `f(x)`。
3. 每次取出两棵频次最小的子树，合并成一棵新树（频次相加），再放回堆。
4. 重复直至堆中只剩一棵树，即为 **Huffman 树**。
5. 沿根→叶遍历，左分支记 `0`、右分支记 `1`，路径即码字 c(x)。

**最优性**：在所有把每个源符号独立编码的前缀码中，Huffman 编码使
平均码长 L 取得最小值，并满足

```
H(X)  ≤  L_Huffman  <  H(X) + 1
```

### 2.2 Shannon-Fano 编码（对照）

按概率降序排列后递归二分，使每次划分两侧概率之和尽量接近。一般有
`L_Shannon-Fano ≥ L_Huffman`，本项目用它来量化 Huffman 的优势。

### 2.3 关键的工程细节

* **字节级 alphabet**：把符号集设为 0..255，因此对任何 UTF-8 文本
  乃至二进制文件都能直接使用。
* **确定性建树**：在 `_build_tree` 中先按 `(freq, sym)` 排序后入堆，
  保证编码端 `fit()` 与解码端 `from_freq_table()` 构造出**完全相同**
  的 Huffman 树。否则在频次出现并列的情况下，两端的 tie-break 顺序
  不同会导致码表不一致、解码出错（这也是本工程开发过程中实际遇到
  并修复的一个 bug）。
* **位流打包**：把 `'0/1'` 字符串按 8 位分组打包成字节，末尾不足 8
  位补 0；在文件头里记录填充位数 `pad`，解码时去除。
* **退化情况**：若文件只含一种符号，人为加入一个频次 0 的虚拟节点，
  保证至少 1 位码长，避免空码字。

### 2.4 文件容器格式 `.huff`

```
+-----------------------------------------+
|  4 B  magic     'HUF1'                  |
|  4 B  原始长度 N (uint32 LE)             |
|  1 B  末尾填充位数 pad (0~7)             |
|  2 B  字母表大小 K (uint16 LE)           |
|  K * (1 B 符号 + 4 B 频次 LE)            |
|  N' B  Huffman 比特流 (末尾补零对齐)     |
+-----------------------------------------+
```

解压时只要把频次表读出，重建相同的 Huffman 树，再按比特流走树即可。
**只要原始数据恢复后的字节序列一一相等，就严格保证了 D == D'**。

---

## 3. 安装与运行

```bash
# 1. 安装依赖（仅绘图需要 matplotlib，单元测试需要 pytest）
pip install -r requirements.txt

# 2. 端到端验证单个文件（含 Kraft 不等式 + 上下界 PASS/FAIL 校验）
python src/main.py verify samples/english.txt --scatter

# 3. 单独压缩 / 解压
python src/main.py compress   samples/english.txt   output/english.huff
python src/main.py decompress output/english.huff   output/english.dec.txt

# 4. 批量评估所有样本并生成 PNG 图表
python src/main.py benchmark --plot

# 5. k 阶扩展信源实验（验证 Shannon 第一定理 L_k/k -> H）
python src/main.py extension samples/repetitive.txt --plot --ks 1 2 3 4

# 6. 跑单元测试
pytest tests/ -v
```

---

## 4. 实验结果（基于 5 份 samples）

### 4.1 汇总表

| 文件             |   N  | \|X\| |   H(X) | L_Huffman | η_Huffman | L_S-F | η_S-F | 压缩比(纯码流) | 无损 |
|------------------|-----:|------:|-------:|----------:|----------:|------:|------:|--------------:|:----:|
| english.txt      | 1643 |   58  | 4.6084 |   4.6342  |  99.44 %  |4.6379 |99.36 %|     1.726x    |  ✅  |
| code.txt         | 1569 |   61  | 4.6424 |   4.6635  |  99.55 %  |4.6750 |99.30 %|     1.715x    |  ✅  |
| chinese.txt      | 1101 |  109  | 5.9940 |   6.0245  |  99.49 %  |6.0363 |99.30 %|     1.328x    |  ✅  |
| random_ascii.txt | 4000 |   95  | 6.5551 |   6.6015  |  99.30 %  |6.6240 |98.96 %|     1.212x    |  ✅  |
| repetitive.txt   |  574 |    4  | 1.0319 |   1.3275  |  77.73 %  |1.3275 |77.73 %|     6.026x    |  ✅  |

> 表里的"无损"列指 D == D'，所有样本均完美还原。

### 4.2 可视化

* `output/fig_entropy_vs_L.png`  — 熵与平均码长对比
* `output/fig_efficiency.png`    — Huffman vs Shannon-Fano 编码效率
* `output/fig_size_compare.png`  — 原始字节 / 纯码流 / 含头文件大小

### 4.3 结果分析

1. **理论不等式 H ≤ L_Huffman < H + 1 全部成立**。
   例如 english.txt 中 H = 4.6084，L = 4.6342，差距仅 0.0258 bit/symbol；
   chinese.txt 上 L − H = 0.0305；自然语言文本的 Huffman 编码效率均在
   **99% 以上**，非常接近熵下限。

2. **Huffman 一致优于或等于 Shannon-Fano**。
   `L_S-F − L_Huffman ≥ 0` 在所有样本上成立（repetitive.txt 上恰好相等，
   因为 alphabet 极小，两种算法收敛到同一棵树）。这与 Huffman 在
   "符号独立编码"前提下的最优性结论一致。

3. **压缩极限取决于信源熵**：
   * `repetitive.txt` 熵仅 1.03 bit/symbol，纯码流压缩比高达 **6.0x**；
   * `random_ascii.txt` 熵高达 6.55 bit/symbol（接近 log2(95) ≈ 6.57），
     仅压缩到 **1.21x**，几乎触及理论下界。
   这正是 Shannon 信源编码定理的直观体现：**没有任何无损算法能把熵为
   H 的信源压缩到平均每符号少于 H 比特**。

4. **小文件下 .huff 文件头开销不可忽略**：
   chinese.txt 的字母表 |X| = 109，仅文件头就约 5×109+11 ≈ 556 B，
   导致含头压缩比甚至 < 1（出现 "负压缩"）。这是工业级压缩器（如
   gzip）会在大文件 / 流式场景里采用规范化 Huffman 表 + 增量自适应
   等手段以摊薄表头开销的根本动机。

5. **alphabet 太小时 η 反而下降**：
   `repetitive.txt` 仅 4 个符号，理想码长 1.03 bit，但 Huffman 受
   "整数位数" 约束，必须给频次较高的 'a' 至少 1 位、其它符号 ≥ 2 位，
   实际 L = 1.33，η = 77.7%。这印证了一个常被忽视的结论：
   **当源符号本身已经接近"几比特"量级时，单符号 Huffman 不再高效，
   需要采用块编码（k-th 扩展信源）或算术编码**。

---

## 5. 进阶实验

### 5.1 块编码 / k 阶扩展信源（Shannon 第一定理）

把连续 k 个字节合并为一个"超符号"再做 Huffman 编码，理论上应满足

```
H(X^k) / k  <=  L_k / k  <  H(X^k)/k + 1/k
```

随 k 增大，每符号码长 `L_k/k` 趋近"熵率" `h = lim H_n(X)/n`，对**有相关性**
的信源，h 通常远小于单符号熵 H(X)。

实测结果（命令 `python src/main.py extension samples/<file> --ks 1 2 3 4`）：

| 文件 | k=1 (单符号) | k=2 | k=3 | k=4 | η 提升 |
|---|---:|---:|---:|---:|---|
| **repetitive.txt** | 1.328 bit (η=77.7%) | 0.652 | 0.648 | 0.438 | 77.7% → **97.3%** |
| **english.txt** | 4.634 bit (η=99.4%) | 3.747 | 2.789 | 2.133 | 每符号近乎对半下降 |

* `repetitive.txt`：单符号 Huffman 因为只有 4 种字符，受整数位数约束效率仅 77.7%；
  k=3 后扩展字母表足够大，**编码效率立刻跃升到 97% 以上**。这是单符号 Huffman 不可
  能达到的；定长码同样不可能。
* `english.txt`：单符号已是 99.4%，但 k=4 时 `L_k/k = 2.13` 甚至**低于** H(X)=4.61，
  这说明 Huffman 在块层面捕获到了字符串相关性（自然语言是高阶 Markov 过程），
  每符号实际码长向真实熵率 h 收敛。

可视化：`output/fig_extension_<file>.png` (左：L_k/k 收敛曲线，右：效率)。

### 5.2 每符号 −log₂p(x) vs Huffman 码长 散点图

理论结论：`-log2 p(x) <= l(x) < -log2 p(x) + 1` —— 每个符号的码长不会超过其
Shannon 信息量加 1。运行：

```bash
python src/main.py verify samples/english.txt --scatter
```

会生成 `output/fig_scatter_english.png`。所有点严格落在 `y = x`（Shannon 下界）
和 `y = x + 1` 两条灰色虚线之间，气泡大小代表概率。

### 5.3 编码合法性：Kraft 不等式 + 上下界 PASS/FAIL

`verify` 子命令会显式打印：

```
[理论性质校验]
  Kraft  Σ 2^(-l_i) : 1.000000   (<= 1 PASS)
  下界 L >= H(X)      : 4.6342 >= 4.6084   (PASS)
  上界 L <  H(X)+1    : 4.6342 <  5.6084   (PASS)
```

* **Kraft 不等式 Σ 2^(-l_i) ≤ 1** 是任何前缀码合法的充要条件，本工程实测
  Huffman 在所有样本上恰好等于 1（即所谓"完整前缀码"，无冗余位）。
* **L ≥ H(X)** 是无噪声编码定理给出的不可逾越的下限。
* **L < H(X) + 1** 是 Huffman 编码的紧致上界。

---

## 6. 复现性与正确性保证

* **多重验证 D == D'**：
  * `verify` 子命令在内存中执行 encode → decode 后对比字节；
  * `compress` + `decompress` 跨进程跑一遍后再用 `filecmp.cmp(shallow=False)`
    做逐字节对比，结果均为 `True`。
* **位流字节边界**：`pad` 字段精确记录末尾填充位数；解码时用
  `num_symbols=N` 终止，不会因填充位被误解为多余字符。
* **零外部依赖的核心**：`huffman.py / shannon_fano.py / metrics.py /
  bitio.py / extension.py` 仅使用 Python 标准库；只有可选的绘图功能依赖
  `matplotlib`，单元测试依赖 `pytest`。
* **pytest 单元测试套件 (43 用例 全部 PASS)**：覆盖随机字节 / 中文 / 全
  256 字符 / 单字符退化 / 跨进程文件 round-trip / Kraft 不等式 / 上下
  界 / Huffman 不劣于 Shannon-Fano / 块编码捕获周期等。

---

## 7. 已知限制与 Future Work

* **大文件性能**：当前 `bitstring` 是 Python `str`，逐位遍历对 1 MB+ 文件较慢；
  生产环境应改为 `bytearray` + 位运算 + 解码端用查表法（state table）加速。
* **表头开销**：小文件下 `.huff` 头部最多达数百字节，可能让"含头压缩比"
  < 1。工业实现（gzip / DEFLATE）会用规范化 Huffman 表 + 增量码长编码进
  一步压缩头部。
* **更高阶模型**：本工程仅做单符号或简单 k-block 统计；进一步可叠加
  LZ77 / 算术编码 / 上下文模型 (PPM) 等。

---

## 8. 个人贡献声明（如组队提交）

> 本项目为个人独立完成。如以小组形式提交，请在此处分别说明每位组员
> 的贡献（算法实现、报告撰写、实验设计、绘图与分析等）。

---

## 9. 参考文献

1. C. E. Shannon, *A Mathematical Theory of Communication*, BSTJ, 1948.
2. D. A. Huffman, *A Method for the Construction of Minimum-Redundancy
   Codes*, Proceedings of the IRE, 1952.
3. T. M. Cover, J. A. Thomas, *Elements of Information Theory*, 2nd ed.,
   Wiley, 2006.
# pro1
