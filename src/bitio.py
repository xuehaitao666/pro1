"""
bitio.py
位流 <-> 字节流 转换工具，以及自定义压缩文件容器格式。

容器格式 (.huff)：
  +-----------------------------+
  | 4 字节  magic    'HUF1'      |
  | 4 字节  原始长度 (uint32 LE) |
  | 1 字节  填充位数 pad (0~7)   |
  | 2 字节  字母表大小 K (uint16 LE) |
  | K * (1B 符号 + 4B 频次 LE)   |
  | N 字节  Huffman 比特流(末尾 pad 位为填充零) |
  +-----------------------------+

这种最紧凑形式之一：解码端只需依赖频次表重建相同的 Huffman 树即可。
"""

from __future__ import annotations

import struct
from typing import Dict, Tuple

MAGIC = b"HUF1"


def bits_to_bytes(bitstring: str) -> Tuple[bytes, int]:
    """
    把 '0/1' 字符串打包为字节，末尾补 0 对齐。
    返回 (字节流, 末尾填充位数)。
    """
    pad = (-len(bitstring)) % 8
    if pad:
        bitstring = bitstring + "0" * pad
    out = bytearray(len(bitstring) // 8)
    for i in range(0, len(bitstring), 8):
        out[i // 8] = int(bitstring[i : i + 8], 2)
    return bytes(out), pad


def bytes_to_bits(data: bytes, pad: int = 0) -> str:
    """把字节流展开为 '0/1' 字符串，去掉末尾 pad 个填充位。"""
    bits = "".join(f"{b:08b}" for b in data)
    if pad:
        bits = bits[: len(bits) - pad]
    return bits


def write_huff_file(
    path: str,
    original_length: int,
    freq_table: Dict[int, int],
    bitstring: str,
) -> int:
    """把压缩结果写入 .huff 容器，返回写入的总字节数。"""
    payload, pad = bits_to_bytes(bitstring)

    items = sorted(freq_table.items())
    if len(items) > 0xFFFF:
        raise ValueError("字母表过大（>65535），超出容器格式限制")

    header = bytearray()
    header += MAGIC
    header += struct.pack("<I", original_length)
    header += struct.pack("<B", pad)
    header += struct.pack("<H", len(items))
    for sym, freq in items:
        header += struct.pack("<BI", sym, freq)

    with open(path, "wb") as f:
        f.write(header)
        f.write(payload)
    return len(header) + len(payload)


def read_huff_file(path: str) -> Tuple[int, Dict[int, int], str]:
    """
    读取 .huff 文件。
    返回 (原始长度, 频次表, 比特字符串)
    """
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != MAGIC:
            raise ValueError(f"非法文件，magic 不匹配：{magic!r}")
        (original_length,) = struct.unpack("<I", f.read(4))
        (pad,) = struct.unpack("<B", f.read(1))
        (k,) = struct.unpack("<H", f.read(2))

        freq_table: Dict[int, int] = {}
        for _ in range(k):
            sym, freq = struct.unpack("<BI", f.read(5))
            freq_table[sym] = freq

        payload = f.read()
        bitstring = bytes_to_bits(payload, pad)

    return original_length, freq_table, bitstring
