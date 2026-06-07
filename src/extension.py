"""
extension.py
k 阶扩展信源（Block / Extension Source）下的 Huffman 编码。

理论背景（Shannon 第一定理 / 无噪声编码定理）：
    对独立同分布信源 X，若把连续 k 个符号合并成一个"超符号" X^k 编码，
    则平均每符号码长 L_k / k 满足
        H(X)  <=  L_k / k  <  H(X) + 1/k
    因此当 k -> ∞ 时 L_k/k -> H(X)，编码效率 eta -> 1。

实践意义：
    - 对极小字母表（例如本工程 repetitive.txt 仅 4 个符号），单符号 Huffman
      因受"整数位数"约束效率仅约 78%；做 k=2/3/4 扩展后效率立刻跃升至 95%+。
    - 这是定长码无法达到、变长码无法在单符号层面达到的极限，由块编码弥补。

注意：
    扩展后符号空间会以 |X|^k 指数增长（256^k）。本模块对 k 设置上限并校验。
"""

from __future__ import annotations

from collections import Counter
from typing import Dict, List, Tuple

from huffman import HuffmanCodec
from metrics import (
    average_code_length,
    coding_efficiency,
    empirical_distribution,
    entropy,
)


def _split_into_blocks(data: bytes, k: int) -> List[bytes]:
    """把字节流按长度 k 切成若干块；最后不足 k 的块用 0x00 补齐。"""
    if k <= 0:
        raise ValueError("k 必须是正整数")
    blocks: List[bytes] = []
    for i in range(0, len(data), k):
        chunk = data[i : i + k]
        if len(chunk) < k:
            chunk = chunk + bytes(k - len(chunk))
        blocks.append(chunk)
    return blocks


def kth_extension_stats(data: bytes, k: int, max_alphabet: int = 1_000_000) -> Dict[str, float]:
    """
    在 k 阶扩展信源上做 Huffman 编码（仅做指标分析，不做实际 I/O）。

    返回字典包含：
      - k                : 扩展阶数
      - n_blocks         : 块数
      - alphabet         : 扩展后字母表大小 (|X^k|)
      - H_block          : H(X^k)，每块的熵 (bit/block)
      - L_block          : Huffman 平均码长 L_k (bit/block)
      - L_per_symbol     : L_k / k （bit/symbol，关键指标）
      - eta              : 编码效率 = H_block / L_block
                            等价于 H(X) / (L_k/k) 当数据足够长
      - upper_bound      : H_block + 1, 理论上界
      - bound_pass       : L_block 是否 < H_block + 1
    """
    blocks = _split_into_blocks(data, k)

    # 扩展信源符号空间过大时，提前阻止以免内存爆炸
    counter = Counter(blocks)
    if len(counter) > max_alphabet:
        raise ValueError(
            f"扩展字母表过大 (|X^{k}| = {len(counter)} > {max_alphabet})"
        )

    p = empirical_distribution(blocks)
    H = entropy(p, base=2)

    codec = HuffmanCodec()
    # HuffmanCodec.fit 接受 bytes，这里把 block 看成"符号"，需要绕一下：
    # 直接用频次表构造，绕开 fit() 内部对 0..255 单字节的假设。
    # block 用 dict[bytes,int] -> 因为 codec 内部用 int 键（0..255），
    # 所以为兼容性，此处采用独立路径：自己构造 code_table。
    code_table = _build_block_codes(counter)

    # 计算指标
    L = sum(p[b] * len(c) for b, c in code_table.items())
    eta = coding_efficiency(H, L)

    return {
        "k": k,
        "n_blocks": len(blocks),
        "alphabet": len(counter),
        "H_block": H,
        "L_block": L,
        "L_per_symbol": L / k,
        "eta": eta,
        "upper_bound": H + 1.0,
        "bound_pass": L < H + 1.0 + 1e-9,
    }


def _build_block_codes(counter: Counter) -> Dict[bytes, str]:
    """对任意可哈希符号集（这里是 bytes 块）构造 Huffman 码表。"""
    import heapq
    from dataclasses import dataclass, field
    from typing import Optional

    @dataclass(order=True)
    class _N:
        freq: int
        tie: int
        sym: object = field(default=None, compare=False)
        left: Optional["_N"] = field(default=None, compare=False)
        right: Optional["_N"] = field(default=None, compare=False)

    items = sorted(counter.items(), key=lambda kv: (kv[1], kv[0]))
    heap: List[_N] = []
    t = 0
    for sym, f in items:
        heapq.heappush(heap, _N(f, t, sym))
        t += 1

    if len(heap) == 1:
        only = heapq.heappop(heap)
        dummy = _N(0, t, None)
        t += 1
        root = _N(only.freq, t, left=only, right=dummy)
    else:
        while len(heap) > 1:
            a = heapq.heappop(heap)
            b = heapq.heappop(heap)
            heapq.heappush(heap, _N(a.freq + b.freq, t, left=a, right=b))
            t += 1
        root = heap[0]

    codes: Dict[bytes, str] = {}

    def dfs(n: _N, prefix: str) -> None:
        if n.left is None and n.right is None:
            if n.sym is not None:
                codes[n.sym] = prefix or "0"
            return
        if n.left is not None:
            dfs(n.left, prefix + "0")
        if n.right is not None:
            dfs(n.right, prefix + "1")

    dfs(root, "")
    return codes


def convergence_table(data: bytes, ks: Tuple[int, ...] = (1, 2, 3, 4)) -> List[Dict[str, float]]:
    """对一系列 k 值跑扩展信源 Huffman，返回每行指标，便于绘图与对比。"""
    rows: List[Dict[str, float]] = []
    for k in ks:
        try:
            r = kth_extension_stats(data, k)
            rows.append(r)
        except ValueError as e:
            rows.append({"k": k, "error": str(e)})
    return rows
