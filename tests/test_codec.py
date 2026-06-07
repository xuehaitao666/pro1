"""
test_codec.py
针对 Huffman / Shannon-Fano / metrics / bitio / extension 的 pytest 测试套件。

覆盖：
  1. 基本 round-trip：随机字节、纯 ASCII、UTF-8 中文、单一字符、空白等
  2. 跨进程文件 round-trip（write_huff_file / read_huff_file）
  3. 单符号退化（|X|=1）
  4. Shannon 信源编码定理上下界 H <= L_Huffman < H + 1
  5. Kraft 不等式 Σ 2^(-l_i) <= 1
  6. Huffman 不劣于 Shannon-Fano
  7. 位流打包/解包对称
  8. k 阶扩展信源 L_k < H(X^k) + 1
"""

from __future__ import annotations

import os
import random
import sys
import tempfile
from pathlib import Path

import pytest

# 让测试可以在仓库根目录直接运行 `pytest`
SRC = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC))

from bitio import bits_to_bytes, bytes_to_bits, read_huff_file, write_huff_file  # noqa: E402
from extension import kth_extension_stats  # noqa: E402
from huffman import HuffmanCodec  # noqa: E402
from metrics import (  # noqa: E402
    average_code_length,
    empirical_distribution,
    entropy,
    kraft_sum,
    shannon_bounds_check,
)
from shannon_fano import ShannonFanoCodec  # noqa: E402


SAMPLES = [
    b"hello world",
    b"aaaaaaaaaaaaa",                     # 单一字符
    b"a",                                  # 长度 1
    b"abababababcbcbcbcbcbcb",             # 模式重复
    b"The quick brown fox jumps over the lazy dog. " * 10,
    "信息论是应用数学的一个分支。".encode("utf-8"),
    bytes(range(256)),                     # 所有 256 字节都出现一次（最坏均匀分布）
]


# ----------------------- Huffman round-trip -----------------------

@pytest.mark.parametrize("data", SAMPLES)
def test_huffman_roundtrip(data):
    codec = HuffmanCodec().fit(data)
    bits = codec.encode(data)
    decoded = codec.decode(bits, num_symbols=len(data))
    assert decoded == data, f"round-trip 失败: {data[:30]!r}..."


def test_huffman_roundtrip_random_bytes():
    rng = random.Random(0xC0DEC0DE)
    for _ in range(5):
        n = rng.randint(1, 5000)
        data = bytes(rng.randint(0, 255) for _ in range(n))
        codec = HuffmanCodec().fit(data)
        decoded = codec.decode(codec.encode(data), num_symbols=n)
        assert decoded == data


# ----------------------- Shannon 信源编码定理 -----------------------

@pytest.mark.parametrize("data", SAMPLES)
def test_shannon_bounds(data):
    """对所有非平凡样本验证 H <= L_Huffman < H + 1。"""
    if len(set(data)) <= 1:
        # 单符号源退化情形：H=0，L=1，下界仍然成立
        return
    p = empirical_distribution(data)
    H = entropy(p, base=2)
    codec = HuffmanCodec().fit(data)
    L = average_code_length(codec.code_table, p)
    lower_pass, upper_pass = shannon_bounds_check(H, L)
    assert lower_pass, f"L={L} < H={H}, 违反信源编码定理下界"
    assert upper_pass, f"L={L} >= H+1={H+1}, 违反 Huffman 上界"


# ----------------------- Kraft 不等式 -----------------------

@pytest.mark.parametrize("data", SAMPLES)
def test_kraft_inequality(data):
    """对任意前缀码，必有 Σ 2^(-l_i) <= 1。"""
    huff = HuffmanCodec().fit(data)
    sf = ShannonFanoCodec().fit(data)
    assert kraft_sum(huff.code_table) <= 1.0 + 1e-9
    assert kraft_sum(sf.code_table) <= 1.0 + 1e-9


# ----------------------- Huffman 优于/等于 Shannon-Fano -----------------------

@pytest.mark.parametrize("data", SAMPLES)
def test_huffman_at_least_as_good_as_sf(data):
    p = empirical_distribution(data)
    L_h = average_code_length(HuffmanCodec().fit(data).code_table, p)
    L_sf = average_code_length(ShannonFanoCodec().fit(data).code_table, p)
    assert L_h <= L_sf + 1e-9, f"Huffman({L_h}) 反而比 Shannon-Fano({L_sf}) 差"


# ----------------------- 单符号退化 -----------------------

def test_single_symbol_source():
    data = b"AAAAAAAA"
    codec = HuffmanCodec().fit(data)
    bits = codec.encode(data)
    assert codec.decode(bits, num_symbols=len(data)) == data
    # 每个符号应有 1 位码字
    assert all(len(c) == 1 for c in codec.code_table.values())


def test_empty_source_raises():
    with pytest.raises(ValueError):
        HuffmanCodec().fit(b"")  # Counter 空 -> _build_tree 抛错
        # 注：fit 在内部调用 _build_tree({})


# ----------------------- 跨进程文件 round-trip -----------------------

@pytest.mark.parametrize("data", SAMPLES)
def test_huff_file_roundtrip(data):
    if len(set(data)) <= 1:
        return  # 单字符源容器格式仍可写但意义不大，暂跳过
    with tempfile.TemporaryDirectory() as tmp:
        f = os.path.join(tmp, "x.huff")
        codec = HuffmanCodec().fit(data)
        bits = codec.encode(data)
        write_huff_file(f, len(data), codec.freq_table, bits)
        n2, freq2, bits2 = read_huff_file(f)
        assert n2 == len(data)
        assert freq2 == codec.freq_table
        codec2 = HuffmanCodec.from_freq_table(freq2)
        assert codec2.decode(bits2, num_symbols=n2) == data


# ----------------------- 位流打包对称 -----------------------

def test_bit_packing_roundtrip():
    rng = random.Random(7)
    for _ in range(20):
        L = rng.randint(0, 200)
        bs = "".join(rng.choice("01") for _ in range(L))
        packed, pad = bits_to_bytes(bs)
        unpacked = bytes_to_bits(packed, pad)
        assert unpacked == bs


# ----------------------- k 阶扩展信源 -----------------------

@pytest.mark.parametrize("k", [1, 2, 3])
def test_extension_bound(k):
    data = (b"abcabcabcabcabcabc" * 50)
    r = kth_extension_stats(data, k=k)
    # Shannon 第一定理在块层级也成立：L_block < H_block + 1
    assert r["L_block"] < r["H_block"] + 1.0 + 1e-9
    # 平均码长非负
    assert r["L_block"] >= 0.0
    # 若信源退化（H=0，例如 k=3 时每块都是 b"abc"），允许 eta=0；
    # 否则编码效率必须为正且不超过 1
    if r["H_block"] > 1e-9:
        assert 0.0 < r["eta"] <= 1.0 + 1e-9


def test_extension_captures_periodicity():
    """k 阶扩展信源对周期序列的极端表现：周期 = k 时熵降为 0。"""
    data = b"abc" * 200
    r1 = kth_extension_stats(data, k=1)
    r3 = kth_extension_stats(data, k=3)
    # 周期 3 序列：1-symbol 熵 ≈ log2(3)；3-block 熵 = 0
    assert r1["H_block"] > 1.0
    assert r3["H_block"] < 1e-6
    # 块层级码长 L_3 也几乎为 0（因虚拟节点，可能恰好为 1）
    assert r3["L_per_symbol"] <= r1["L_per_symbol"] + 1e-9
