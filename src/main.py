"""
main.py
工程入口（命令行）：

  compress   - 把任意文本文件压缩为 .huff
  decompress - 把 .huff 还原为原文件
  verify     - 一次性跑完 D -> compress -> C -> decompress -> D'，
               并打印信源熵、平均码长、编码效率、压缩率等指标，
               同时和 Shannon-Fano 编码对比。
  benchmark  - 在 samples/ 下所有样本上批量评估，输出汇总表 + 可视化。

用法示例：
  python src/main.py verify samples/english.txt
  python src/main.py compress samples/english.txt output/english.huff
  python src/main.py decompress output/english.huff output/english.dec.txt
  python src/main.py benchmark
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple

try:  # Windows 终端默认 GBK，强制 UTF-8 以便正确显示中文/Unicode
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

# 让脚本既能 `python src/main.py` 又能从其他目录运行
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from bitio import read_huff_file, write_huff_file  # noqa: E402
from extension import convergence_table  # noqa: E402
from huffman import HuffmanCodec  # noqa: E402
from metrics import (  # noqa: E402
    average_code_length,
    coding_efficiency,
    compression_ratio,
    empirical_distribution,
    entropy,
    kraft_sum,
    redundancy,
    shannon_bounds_check,
    space_saving,
)
from shannon_fano import ShannonFanoCodec  # noqa: E402

PROJECT_ROOT = SRC_DIR.parent


# ----------------------- 子命令实现 -----------------------

def cmd_compress(args: argparse.Namespace) -> None:
    src = Path(args.input)
    dst = Path(args.output)
    dst.parent.mkdir(parents=True, exist_ok=True)

    data = src.read_bytes()
    codec = HuffmanCodec().fit(data)
    bitstring = codec.encode(data)
    written = write_huff_file(str(dst), len(data), codec.freq_table, bitstring)

    print(f"[compress] {src} -> {dst}")
    print(f"  原始字节: {len(data)}  压缩后字节: {written}  压缩比: {len(data)/max(written,1):.3f}x")


def cmd_decompress(args: argparse.Namespace) -> None:
    src = Path(args.input)
    dst = Path(args.output)
    dst.parent.mkdir(parents=True, exist_ok=True)

    n, freq_table, bitstring = read_huff_file(str(src))
    codec = HuffmanCodec.from_freq_table(freq_table)
    data = codec.decode(bitstring, num_symbols=n)
    dst.write_bytes(data)

    print(f"[decompress] {src} -> {dst}")
    print(f"  恢复字节数: {len(data)}  期望: {n}  {'OK' if len(data)==n else 'MISMATCH'}")


def _format_kv(kv: List[Tuple[str, str]]) -> str:
    width = max(len(k) for k, _ in kv)
    return "\n".join(f"  {k.ljust(width)} : {v}" for k, v in kv)


def _verify_one(path: Path, show_codebook_top: int = 12) -> Dict[str, float]:
    data = path.read_bytes()
    n = len(data)
    if n == 0:
        raise ValueError(f"{path} 为空文件")

    # ---------- 信源统计 ----------
    p = empirical_distribution(data)
    H = entropy(p, base=2)

    # ---------- Huffman ----------
    huff = HuffmanCodec().fit(data)
    huff_bits = huff.encode(data)
    huff_decoded = huff.decode(huff_bits, num_symbols=n)
    huff_lossless = huff_decoded == data
    L_huff = average_code_length(huff.code_table, p)
    eta_huff = coding_efficiency(H, L_huff)
    R_huff = redundancy(H, L_huff)

    # 用容器格式实际写盘以得到真实压缩字节数
    out_path = PROJECT_ROOT / "output" / (path.stem + ".huff")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    file_bytes = write_huff_file(str(out_path), n, huff.freq_table, huff_bits)

    # ---------- Shannon-Fano（仅做对比，不写盘） ----------
    sf = ShannonFanoCodec().fit(data)
    sf_bits = sf.encode(data)
    sf_decoded = sf.decode(sf_bits)
    sf_lossless = sf_decoded == data
    L_sf = average_code_length(sf.code_table, p)
    eta_sf = coding_efficiency(H, L_sf)

    # ---------- 输出报告 ----------
    print("=" * 78)
    print(f"文件: {path}")
    print(f"  字节数 N = {n}    字母表大小 |X| = {len(p)}")
    print(f"  信源熵 H(X) = {H:.4f} bit/symbol")
    print()
    print("[Huffman 编码]")
    print(_format_kv([
        ("平均码长 L",       f"{L_huff:.4f} bit/symbol"),
        ("编码效率 η = H/L", f"{eta_huff*100:.2f} %"),
        ("冗余度 R = 1-η",   f"{R_huff*100:.2f} %"),
        ("纯码流位数",       f"{len(huff_bits)} bit  (= {len(huff_bits)/8:.1f} byte)"),
        ("含头文件大小",     f"{file_bytes} byte"),
        ("原始位数 (8N)",    f"{8*n} bit"),
        ("压缩比 (纯码流)",   f"{compression_ratio(8*n, len(huff_bits)):.3f}x"),
        ("压缩比 (含头)",     f"{compression_ratio(n, file_bytes):.3f}x"),
        ("空间节省 (含头)",   f"{space_saving(n, file_bytes)*100:.2f} %"),
        ("无损还原 D == D'",  "TRUE" if huff_lossless else "FALSE"),
    ]))
    print()
    print("[Shannon-Fano 编码 (对比)]")
    print(_format_kv([
        ("平均码长 L_SF",    f"{L_sf:.4f} bit/symbol"),
        ("编码效率 η_SF",     f"{eta_sf*100:.2f} %"),
        ("无损还原",          "TRUE" if sf_lossless else "FALSE"),
        ("L_SF - L_Huffman", f"{L_sf - L_huff:+.4f} bit/symbol  (Huffman {'更优' if L_huff<=L_sf else '更差'})"),
    ]))

    # ---------- 理论性质校验：Kraft 不等式 + 编码定理上下界 ----------
    K = kraft_sum(huff.code_table)
    lower_pass, upper_pass = shannon_bounds_check(H, L_huff)
    print()
    print("[理论性质校验]")
    print(_format_kv([
        ("Kraft  Σ 2^(-l_i)",   f"{K:.6f}   ({'<= 1 PASS' if K <= 1 + 1e-9 else 'FAIL'})"),
        ("下界 L >= H(X)",      f"{L_huff:.4f} >= {H:.4f}   ({'PASS' if lower_pass else 'FAIL'})"),
        ("上界 L <  H(X)+1",    f"{L_huff:.4f} <  {H+1:.4f}   ({'PASS' if upper_pass else 'FAIL'})"),
    ]))

    if show_codebook_top > 0:
        print()
        print(f"[Huffman 码表 Top-{show_codebook_top}]")
        rows = huff.describe()[:show_codebook_top]
        print(f"  {'symbol':<10}{'freq':<10}{'p(x)':<10}{'-log2 p':<10}{'code':<20}{'len':<5}")
        import math as _m
        for sym, freq, code in rows:
            ch = chr(sym) if 32 <= sym < 127 else f"\\x{sym:02x}"
            px = freq / n
            ideal = -_m.log2(px) if px > 0 else float("inf")
            print(f"  {ch!r:<10}{freq:<10}{px:<10.4f}{ideal:<10.4f}{code:<20}{len(code):<5}")

    return {
        "name": path.name,
        "N": n,
        "alphabet": len(p),
        "H": H,
        "L_huff": L_huff,
        "eta_huff": eta_huff,
        "L_sf": L_sf,
        "eta_sf": eta_sf,
        "raw_bits": 8 * n,
        "huff_bits": len(huff_bits),
        "file_bytes": file_bytes,
        "lossless": huff_lossless and sf_lossless,
    }


def cmd_verify(args: argparse.Namespace) -> None:
    path = Path(args.input)
    _verify_one(path, show_codebook_top=args.top)
    if args.scatter:
        try:
            _make_codeword_scatter(path)
        except Exception as e:  # noqa: BLE001
            print(f"散点图生成失败：{e}")


def cmd_extension(args: argparse.Namespace) -> None:
    """k 阶扩展信源 Huffman 编码：观察 L_k/k 收敛到 H 的过程。"""
    path = Path(args.input)
    data = path.read_bytes()
    ks = tuple(args.ks)

    rows = convergence_table(data, ks=ks)

    # 计算单符号熵作为参考
    from metrics import empirical_distribution as _ep
    H_single = entropy(_ep(data), base=2)

    print("=" * 78)
    print(f"k 阶扩展信源 Huffman 实验  ({path.name})")
    print(f"  H(X) = {H_single:.4f} bit/symbol  (one-symbol entropy, baseline)")
    print()
    header = f"{'k':>3}{'|X^k|':>9}{'n_blocks':>10}{'H(X^k)':>10}{'L_k':>9}{'L_k/k':>9}{'eta':>9}{'L<H+1':>8}"
    print(header)
    print("-" * len(header))
    for r in rows:
        if "error" in r:
            print(f"{r['k']:>3}  -- skipped: {r['error']}")
            continue
        ok = "PASS" if r["bound_pass"] else "FAIL"
        print(
            f"{int(r['k']):>3}{int(r['alphabet']):>9}{int(r['n_blocks']):>10}"
            f"{r['H_block']:>10.4f}{r['L_block']:>9.4f}{r['L_per_symbol']:>9.4f}"
            f"{r['eta']*100:>8.2f}%{ok:>8}"
        )

    if args.plot:
        try:
            _plot_extension(rows, H_single, path.stem)
        except Exception as e:  # noqa: BLE001
            print(f"绘图失败：{e}")


def cmd_benchmark(args: argparse.Namespace) -> None:
    samples_dir = PROJECT_ROOT / "samples"
    files = sorted(p for p in samples_dir.iterdir() if p.is_file())
    if not files:
        print(f"目录 {samples_dir} 下没有样本文件")
        return

    results = []
    for p in files:
        try:
            results.append(_verify_one(p, show_codebook_top=0))
        except Exception as e:  # noqa: BLE001
            print(f"  跳过 {p.name}: {e}")

    # 汇总表
    print("\n" + "=" * 78)
    print("BENCHMARK SUMMARY")
    print("=" * 78)
    header = f"{'file':<22}{'N':>8}{'|X|':>6}{'H':>9}{'L_huff':>9}{'eta_h%':>8}{'L_sf':>9}{'eta_sf%':>9}{'CR':>8}{'lossless':>10}"
    print(header)
    print("-" * len(header))
    for r in results:
        cr = (r["raw_bits"] / max(r["huff_bits"], 1))
        print(
            f"{r['name']:<22}{r['N']:>8}{r['alphabet']:>6}"
            f"{r['H']:>9.4f}{r['L_huff']:>9.4f}{r['eta_huff']*100:>8.2f}"
            f"{r['L_sf']:>9.4f}{r['eta_sf']*100:>9.2f}"
            f"{cr:>8.3f}{('YES' if r['lossless'] else 'NO'):>10}"
        )

    if args.plot:
        try:
            _make_plots(results)
        except Exception as e:  # noqa: BLE001
            print(f"绘图失败：{e}")


def _make_plots(results: List[Dict[str, float]]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = PROJECT_ROOT / "output"
    out_dir.mkdir(parents=True, exist_ok=True)

    names = [r["name"] for r in results]
    H = [r["H"] for r in results]
    L_h = [r["L_huff"] for r in results]
    L_sf = [r["L_sf"] for r in results]
    eta_h = [r["eta_huff"] * 100 for r in results]
    eta_sf = [r["eta_sf"] * 100 for r in results]

    # 图1：熵 vs 平均码长
    x = range(len(names))
    fig, ax = plt.subplots(figsize=(10, 5))
    width = 0.25
    ax.bar([i - width for i in x], H, width, label="H(X)  entropy")
    ax.bar(list(x), L_h, width, label="L  Huffman")
    ax.bar([i + width for i in x], L_sf, width, label="L  Shannon-Fano")
    ax.set_xticks(list(x))
    ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_ylabel("bit / symbol")
    ax.set_title("Entropy vs. Average Code Length")
    ax.legend()
    fig.tight_layout()
    p1 = out_dir / "fig_entropy_vs_L.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)

    # 图2：编码效率
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar([i - width / 2 for i in x], eta_h, width, label="Huffman η")
    ax.bar([i + width / 2 for i in x], eta_sf, width, label="Shannon-Fano η")
    ax.axhline(100, color="gray", linestyle="--", linewidth=1)
    ax.set_xticks(list(x))
    ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_ylabel("efficiency η (%)")
    ax.set_ylim(0, 110)
    ax.set_title("Coding Efficiency η = H / L")
    ax.legend()
    fig.tight_layout()
    p2 = out_dir / "fig_efficiency.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)

    # 图3：原始 vs 压缩字节
    raw_bytes = [r["raw_bits"] // 8 for r in results]
    huff_bytes = [r["huff_bits"] / 8 for r in results]
    file_bytes = [r["file_bytes"] for r in results]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar([i - width for i in x], raw_bytes, width, label="raw bytes")
    ax.bar(list(x), huff_bytes, width, label="huffman bitstream")
    ax.bar([i + width for i in x], file_bytes, width, label=".huff file (with header)")
    ax.set_xticks(list(x))
    ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_ylabel("size (bytes)")
    ax.set_title("File Size: original vs compressed")
    ax.legend()
    fig.tight_layout()
    p3 = out_dir / "fig_size_compare.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)

    print(f"\n[plot] 已生成: {p1.name}, {p2.name}, {p3.name}  (位于 {out_dir})")


def _make_codeword_scatter(path: Path) -> None:
    """每个符号画一个点：x = -log2 p(x)，y = Huffman 码长。
    理想情况下点应紧贴 y = x 的 45° 线（Shannon 信息量），
    但因 Huffman 码长是整数，会落在阶梯上。"""
    import math as _m
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = path.read_bytes()
    n = len(data)
    huff = HuffmanCodec().fit(data)
    p = empirical_distribution(data)

    xs, ys, sizes = [], [], []
    for sym, code in huff.code_table.items():
        px = p.get(sym, 0.0)
        if px <= 0:
            continue
        xs.append(-_m.log2(px))
        ys.append(len(code))
        sizes.append(20 + 200 * px)  # 用气泡大小表示概率

    fig, ax = plt.subplots(figsize=(8, 6))
    lim = max(max(xs), max(ys)) + 1
    ax.plot([0, lim], [0, lim], "--", color="gray", label="Shannon limit  l = -log2 p")
    ax.plot([0, lim], [1, lim + 1], ":", color="lightgray", label="upper bound  l = -log2 p + 1")
    ax.scatter(xs, ys, s=sizes, alpha=0.7, edgecolors="navy")
    ax.set_xlabel("ideal length  -log2 p(x)   (bits)")
    ax.set_ylabel("Huffman code length  l(x)   (bits)")
    ax.set_title(f"Per-symbol code length vs Shannon information  ({path.name})")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out = PROJECT_ROOT / "output" / f"fig_scatter_{path.stem}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[plot] 散点图已生成: {out.name}  (N={n}, |X|={len(p)})")


def _plot_extension(rows, H: float, stem: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    valid = [r for r in rows if "error" not in r]
    ks = [r["k"] for r in valid]
    L_per = [r["L_per_symbol"] for r in valid]
    eta = [r["eta"] * 100 for r in valid]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.plot(ks, L_per, "o-", label="L_k / k  (Huffman)")
    ax1.axhline(H, color="red", linestyle="--", label=f"H(X) = {H:.4f}")
    ax1.set_xlabel("block size k")
    ax1.set_ylabel("bit / symbol")
    ax1.set_title("Convergence to entropy")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(ks, eta, "s-", color="tab:green")
    ax2.axhline(100, color="gray", linestyle="--")
    ax2.set_xlabel("block size k")
    ax2.set_ylabel("efficiency η  (%)")
    ax2.set_ylim(min(eta) - 2, 102)
    ax2.set_title("Coding efficiency vs k")
    ax2.grid(alpha=0.3)

    fig.suptitle(f"k-th Extension Source Huffman ({stem})")
    fig.tight_layout()
    out = PROJECT_ROOT / "output" / f"fig_extension_{stem}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[plot] 扩展信源收敛曲线已生成: {out.name}")


# ----------------------- CLI -----------------------

def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Project 1 - Lossless Source Coding (Huffman) Verification Suite"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_c = sub.add_parser("compress", help="把文本文件压缩为 .huff")
    p_c.add_argument("input")
    p_c.add_argument("output")
    p_c.set_defaults(func=cmd_compress)

    p_d = sub.add_parser("decompress", help="把 .huff 解压为原文件")
    p_d.add_argument("input")
    p_d.add_argument("output")
    p_d.set_defaults(func=cmd_decompress)

    p_v = sub.add_parser("verify", help="对单个文件做完整端到端验证")
    p_v.add_argument("input")
    p_v.add_argument("--top", type=int, default=12, help="打印前 N 个码字（默认 12）")
    p_v.add_argument("--scatter", action="store_true",
                     help="生成每符号 -log2(p) vs 码长 散点图")
    p_v.set_defaults(func=cmd_verify)

    p_b = sub.add_parser("benchmark", help="批量评估 samples/ 下所有文件")
    p_b.add_argument("--plot", action="store_true", help="额外生成 PNG 图表")
    p_b.set_defaults(func=cmd_benchmark)

    p_e = sub.add_parser(
        "extension",
        help="k 阶扩展信源 Huffman 实验（验证 Shannon 第一定理 L_k/k -> H）",
    )
    p_e.add_argument("input")
    p_e.add_argument(
        "--ks", type=int, nargs="+", default=[1, 2, 3, 4],
        help="要测试的块大小（默认 1 2 3 4）",
    )
    p_e.add_argument("--plot", action="store_true", help="生成收敛曲线 PNG")
    p_e.set_defaults(func=cmd_extension)

    args = parser.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
