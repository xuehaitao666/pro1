"""
shannon_fano.py
Shannon-Fano 编码（自顶向下递归二分）。

算法：
  1. 按概率降序排列符号。
  2. 把列表分成两半，使两半概率之和尽量接近。
  3. 上半部分前缀加 '0'，下半部分前缀加 '1'。
  4. 对两半递归操作，直到每个子集只剩一个符号。

注意：Shannon-Fano 不一定最优（这是它与 Huffman 的关键区别），
本模块用作"对照组"以验证 Huffman 在编码效率上的优越性。
"""

from __future__ import annotations

from collections import Counter
from typing import Dict, List, Tuple


def _split(items: List[Tuple[int, int]]) -> int:
    """寻找一个分割点，使前后两部分频次之和差最小。返回左半部分长度。"""
    total = sum(f for _, f in items)
    best_idx = 1
    best_diff = float("inf")
    acc = 0
    for i in range(len(items) - 1):
        acc += items[i][1]
        diff = abs(acc - (total - acc))
        if diff < best_diff:
            best_diff = diff
            best_idx = i + 1
    return best_idx


def _build_codes(items: List[Tuple[int, int]], prefix: str, codes: Dict[int, str]) -> None:
    if len(items) == 1:
        codes[items[0][0]] = prefix or "0"
        return
    k = _split(items)
    left, right = items[:k], items[k:]
    _build_codes(left, prefix + "0", codes)
    _build_codes(right, prefix + "1", codes)


class ShannonFanoCodec:
    """Shannon-Fano 编/解码器，仅用于对比演示。"""

    def __init__(self) -> None:
        self.freq_table: Dict[int, int] = {}
        self.code_table: Dict[int, str] = {}
        self._inv_table: Dict[str, int] = {}

    def fit(self, data: bytes) -> "ShannonFanoCodec":
        self.freq_table = dict(Counter(data))
        items = sorted(self.freq_table.items(), key=lambda kv: (-kv[1], kv[0]))
        codes: Dict[int, str] = {}
        _build_codes(items, "", codes)
        self.code_table = codes
        self._inv_table = {v: k for k, v in codes.items()}
        return self

    def encode(self, data: bytes) -> str:
        return "".join(self.code_table[b] for b in data)

    def decode(self, bitstring: str) -> bytes:
        out = bytearray()
        buf = ""
        for ch in bitstring:
            buf += ch
            if buf in self._inv_table:
                out.append(self._inv_table[buf])
                buf = ""
        if buf:
            raise ValueError("解码失败：剩余位无法对应任何码字")
        return bytes(out)
