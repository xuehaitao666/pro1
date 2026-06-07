"""
huffman.py
经典 Huffman 无损信源编码实现。

核心思想：
  1. 统计信源符号的频率，建立优先队列（最小堆）。
  2. 每次取出两个频率最小的节点合并成新节点，频率为二者之和，
     直至合并成一棵 Huffman 树。
  3. 从根到叶的路径标 0/1 即为该符号的前缀码。
  4. 频率越高的符号码长越短，从而使平均码长接近信源熵。
"""

from __future__ import annotations

import heapq
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple


@dataclass(order=True)
class _Node:
    """Huffman 树节点。order=True 让 heapq 可按 (freq, tie) 排序。"""
    freq: int
    tie: int  # 防止 freq 相同时无法比较 symbol
    symbol: Optional[int] = field(default=None, compare=False)
    left: Optional["_Node"] = field(default=None, compare=False)
    right: Optional["_Node"] = field(default=None, compare=False)

    @property
    def is_leaf(self) -> bool:
        return self.left is None and self.right is None


def _build_tree(freq_table: Dict[int, int]) -> _Node:
    """根据频率表构造 Huffman 树，返回根节点。"""
    if not freq_table:
        raise ValueError("空信源，无法构造 Huffman 树")

    heap: List[_Node] = []
    counter = 0
    # 按 (freq, sym) 排序后再入堆，保证 fit() 与 from_freq_table() 构造出
    # 完全一致的 Huffman 树（避免因字典遍历顺序不同导致编/解码端码表不同）。
    for sym, f in sorted(freq_table.items(), key=lambda kv: (kv[1], kv[0])):
        heapq.heappush(heap, _Node(freq=f, tie=counter, symbol=sym))
        counter += 1

    # 仅有一个符号的退化情况：人为引入一个 0 频虚拟节点保证至少 1 位码长
    if len(heap) == 1:
        only = heapq.heappop(heap)
        dummy = _Node(freq=0, tie=counter, symbol=None)
        counter += 1
        merged = _Node(freq=only.freq, tie=counter, left=only, right=dummy)
        return merged

    while len(heap) > 1:
        a = heapq.heappop(heap)
        b = heapq.heappop(heap)
        merged = _Node(
            freq=a.freq + b.freq,
            tie=counter,
            left=a,
            right=b,
        )
        counter += 1
        heapq.heappush(heap, merged)

    return heap[0]


def _build_codes(root: _Node) -> Dict[int, str]:
    """从 Huffman 树生成 symbol -> '0/1 字符串' 的码表。"""
    codes: Dict[int, str] = {}

    def dfs(node: _Node, prefix: str) -> None:
        if node.is_leaf:
            if node.symbol is not None:
                codes[node.symbol] = prefix or "0"
            return
        if node.left is not None:
            dfs(node.left, prefix + "0")
        if node.right is not None:
            dfs(node.right, prefix + "1")

    dfs(root, "")
    return codes


class HuffmanCodec:
    """Huffman 编/解码器。在字节级（0..255）上工作，故对任意二进制内容均可处理。"""

    def __init__(self) -> None:
        self.freq_table: Dict[int, int] = {}
        self.code_table: Dict[int, str] = {}
        self._root: Optional[_Node] = None

    # -------------- 构造 --------------
    def fit(self, data: bytes) -> "HuffmanCodec":
        """根据输入字节统计频率并生成码表。"""
        self.freq_table = dict(Counter(data))
        self._root = _build_tree(self.freq_table)
        self.code_table = _build_codes(self._root)
        return self

    @classmethod
    def from_freq_table(cls, freq_table: Dict[int, int]) -> "HuffmanCodec":
        codec = cls()
        codec.freq_table = dict(freq_table)
        codec._root = _build_tree(codec.freq_table)
        codec.code_table = _build_codes(codec._root)
        return codec

    # -------------- 编码 --------------
    def encode(self, data: bytes) -> str:
        """把字节序列编码成 '0/1' 字符串（不含字节对齐填充）。"""
        if not self.code_table:
            raise RuntimeError("尚未 fit，码表为空")
        out: List[str] = []
        for byte in data:
            try:
                out.append(self.code_table[byte])
            except KeyError as e:
                raise KeyError(f"符号 {byte} 不在码表中，可能未在训练数据中出现") from e
        return "".join(out)

    # -------------- 解码 --------------
    def decode(self, bitstring: str, num_symbols: Optional[int] = None) -> bytes:
        """
        把 '0/1' 字符串解码回字节序列。
        num_symbols 用于精确控制解码符号数（防止尾部填充位被误解码）。
        """
        if self._root is None:
            raise RuntimeError("尚未 fit，无法解码")
        out = bytearray()
        node = self._root
        produced = 0
        for ch in bitstring:
            node = node.left if ch == "0" else node.right
            if node is None:
                raise ValueError("非法码字，解码失败")
            if node.is_leaf:
                if node.symbol is not None:
                    out.append(node.symbol)
                    produced += 1
                node = self._root
                if num_symbols is not None and produced >= num_symbols:
                    break
        if num_symbols is not None and produced != num_symbols:
            raise ValueError(
                f"解码长度不匹配：期望 {num_symbols}，实际 {produced}"
            )
        return bytes(out)

    # -------------- 辅助 --------------
    def describe(self) -> List[Tuple[int, int, str]]:
        """返回 (符号, 频次, 码字) 列表，按频次降序便于打印。"""
        rows = []
        for sym, code in self.code_table.items():
            rows.append((sym, self.freq_table.get(sym, 0), code))
        rows.sort(key=lambda r: (-r[1], r[0]))
        return rows

    @property
    def alphabet_size(self) -> int:
        return len(self.code_table)
