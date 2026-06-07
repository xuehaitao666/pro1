"""
metrics.py
信息论指标计算工具：
  - 经验概率分布
  - 信源熵 H(X)
  - 平均码长 L
  - 编码效率 eta = H(X) / L
  - 冗余度 R = 1 - eta
  - 压缩率 / 压缩比
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Dict, Iterable, Mapping, Tuple


def empirical_distribution(symbols: Iterable) -> Dict[object, float]:
    """根据样本计算经验概率分布 p(x)。"""
    counter = Counter(symbols)
    total = sum(counter.values())
    if total == 0:
        return {}
    return {sym: cnt / total for sym, cnt in counter.items()}


def entropy(probabilities: Mapping[object, float], base: float = 2.0) -> float:
    """
    计算离散随机变量的熵 H(X) = -Σ p(x) log_b p(x)。
    默认以 2 为底，单位为 bit/symbol。
    """
    h = 0.0
    for p in probabilities.values():
        if p > 0:
            h -= p * math.log(p, base)
    return h


def average_code_length(
    code_table: Mapping[object, str],
    probabilities: Mapping[object, float],
) -> float:
    """
    平均码长 L = Σ p(x) * len(c(x))，单位 bit/symbol。
    code_table 的值是用 '0'/'1' 构成的字符串。
    """
    L = 0.0
    for sym, code in code_table.items():
        p = probabilities.get(sym, 0.0)
        L += p * len(code)
    return L


def coding_efficiency(H: float, L: float) -> float:
    """编码效率 eta = H / L，1 表示达到信源熵下限。"""
    if L <= 0:
        return 0.0
    return H / L


def redundancy(H: float, L: float) -> float:
    """冗余度 R = 1 - eta。"""
    return 1.0 - coding_efficiency(H, L)


def kraft_sum(code_table: Mapping[object, str]) -> float:
    """
    Kraft 不等式左端：Σ 2^(-l_i)。
    对任意前缀码（瞬时码），必满足 kraft_sum <= 1；最优 Huffman 码通常等于 1
    （或当字母表大小为 1 时为 0.5，因为引入了虚拟节点）。
    """
    s = 0.0
    for code in code_table.values():
        s += 2 ** (-len(code))
    return s


def kraft_inequality_holds(code_table: Mapping[object, str], tol: float = 1e-9) -> bool:
    """检验 Σ 2^(-l_i) <= 1 是否成立。"""
    return kraft_sum(code_table) <= 1.0 + tol


def shannon_bounds_check(H: float, L: float) -> Tuple[bool, bool]:
    """
    校验 Shannon 信源编码定理的两条边界：
        (1) L >= H        (下界 / Noiseless Source Coding Theorem 必要条件)
        (2) L <  H + 1    (Huffman 上界)
    返回 (lower_pass, upper_pass)。
    """
    eps = 1e-9
    lower_pass = L >= H - eps
    upper_pass = L < H + 1.0 + eps
    return lower_pass, upper_pass


def compression_ratio(original_bits: int, compressed_bits: int) -> float:
    """
    压缩比 = 原始位数 / 压缩后位数。
    例如 4.0 表示压缩到原来的 1/4。
    """
    if compressed_bits <= 0:
        return float("inf")
    return original_bits / compressed_bits


def space_saving(original_bits: int, compressed_bits: int) -> float:
    """
    空间节省率 = 1 - compressed/original。
    例如 0.45 表示节省了 45% 的空间。
    """
    if original_bits <= 0:
        return 0.0
    return 1.0 - compressed_bits / original_bits
