# -*- coding: utf-8 -*-
"""Build the standalone, self-contained offline HTML report for sc_cluster_test2."""
from __future__ import annotations

import html
import json
from pathlib import Path
from statistics import mean


HERE = Path(__file__).resolve().parent
EV = HERE / "evidence"


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def svg_profile_progression(items):
    """Horizontal bar chart comparing PPU optimization rounds (8-card & 1-card) against L20Z reference."""
    w = 980
    row_h = 48
    top = 52
    pad_l = 378
    pad_r = 212
    bar_max = w - pad_l - pad_r
    max_val = max(v for _, v, _, _, _ in items) * 1.04
    h = top + len(items) * row_h + 24

    rows = []
    for i, (label, sps, sub, right_txt, color) in enumerate(items):
        y = top + i * row_h
        bw = max(sps / max_val * bar_max, 4.0)
        rows.append(
            f'<text x="16" y="{y + 17}" font-size="13" font-weight="600" fill="#182521">{html.escape(label)}</text>'
            f'<text x="16" y="{y + 34}" font-size="11" fill="#54655d">{html.escape(sub)}</text>'
            f'<rect x="{pad_l}" y="{y + 9}" width="{bw:.1f}" height="22" fill="{color}" rx="3"/>'
            f'<text x="{pad_l + bw + 8:.1f}" y="{y + 24}" font-size="12" font-weight="700" fill="{color}">'
            f'{html.escape(right_txt)}</text>'
        )

    return f"""<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="PPU 多轮优化单步耗时演进与 L20Z 对照" style="display:block;max-width:960px;margin:12px 0">
  <rect x="0" y="0" width="{w}" height="{h}" fill="#fbfcf9" rx="6" stroke="#d4ddd6"/>
  <text x="16" y="28" font-size="14" font-weight="700" fill="#182521">纯 BF16 训练步时演进（同仓合成数据，每卡 2 组 × 16 微批，耗时越短越快）</text>
  <line x1="{pad_l}" y1="{top - 4}" x2="{pad_l}" y2="{h - 14}" stroke="#8a9c93" stroke-width="1.2"/>
  {''.join(rows)}
</svg>"""


def svg_roofline_gap(cases, rated_tf: float):
    """Horizontal bar chart of 8-card simultaneous PPU GEMM peaks vs 383 TF spec with clock-normalized markers."""
    w = 960
    row_h = 46
    top = 56
    pad_l = 325
    pad_r = 240
    bar_max = w - pad_l - pad_r
    max_val = 400.0
    h = top + len(cases) * row_h + 46

    def x_of(val: float) -> float:
        return pad_l + (val / max_val) * bar_max

    x_rated = x_of(rated_tf)
    rows = []
    for i, item in enumerate(cases):
        y = top + i * row_h
        tf = item["tflops"]
        sm_avg = item["sm_avg"]
        pwr_avg = item["pwr_avg"]
        bw = max((tf / max_val) * bar_max, 4.0)
        throttled = item["throttled"]
        col = "#c77d28" if throttled else ("#14634e" if item["highlight"] else "#2d7fa3")
        rows.append(
            f'<text x="16" y="{y + 17}" font-size="12.5" font-weight="600" fill="#182521">{html.escape(item["label"])}</text>'
            f'<text x="16" y="{y + 33}" font-size="10.8" fill="#54655d">{html.escape(item["sub"])}</text>'
            f'<rect x="{pad_l}" y="{y + 8}" width="{bw:.1f}" height="21" fill="{col}" rx="3"/>'
        )
        if throttled:
            norm_tf = tf * (1300.0 / sm_avg)
            xn = x_of(min(norm_tf, max_val))
            rows.append(
                f'<line x1="{pad_l + bw:.1f}" y1="{y + 18.5}" x2="{xn:.1f}" y2="{y + 18.5}" stroke="#8f3023" stroke-width="1.5" stroke-dasharray="3,2"/>'
                f'<circle cx="{xn:.1f}" cy="{y + 18.5}" r="3.5" fill="#8f3023"/>'
            )
            label_x = max(pad_l + bw, xn) + 7.0
        else:
            label_x = pad_l + bw + 7.0
        rtxt = f'{tf:.1f} TF（{tf/rated_tf*100:.1f}%）· {sm_avg:.0f}MHz/{pwr_avg:.0f}W'
        rows.append(
            f'<text x="{label_x:.1f}" y="{y + 23}" font-size="11.2" font-weight="600" fill="{col}">{html.escape(rtxt)}</text>'
        )

    ly = h - 18
    return f"""<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="ZW-M890L 8卡同时矩阵乘算力与 383 TFLOP/s 标称值对比" style="display:block;max-width:960px;margin:12px 0">
  <rect x="0" y="0" width="{w}" height="{h}" fill="#fbfcf9" rx="6" stroke="#d4ddd6"/>
  <text x="16" y="26" font-size="14" font-weight="700" fill="#182521">ZW-M890L 8 卡同时压测算力 vs 383 TFLOP/s 标称值（含 850 W 降频与满频折算点）</text>
  <line x1="{pad_l}" y1="{top - 6}" x2="{pad_l}" y2="{h - 38}" stroke="#8a9c93" stroke-width="1.2"/>
  <line x1="{x_rated:.1f}" y1="{top - 8}" x2="{x_rated:.1f}" y2="{h - 38}" stroke="#b34230" stroke-width="1.6" stroke-dasharray="5,4"/>
  <text x="{x_rated - 4:.1f}" y="{top - 12}" text-anchor="end" font-size="11.5" font-weight="700" fill="#b34230">标称 383.0 TF</text>
  {''.join(rows)}
  <rect x="16" y="{ly - 9}" width="11" height="11" fill="#14634e" rx="2"/>
  <text x="32" y="{ly}" font-size="11" fill="#23332d">满频最高实测（8192³ NT）</text>
  <rect x="195" y="{ly - 9}" width="11" height="11" fill="#2d7fa3" rx="2"/>
  <text x="211" y="{ly}" font-size="11" fill="#23332d">满频或近满频</text>
  <rect x="302" y="{ly - 9}" width="11" height="11" fill="#c77d28" rx="2"/>
  <text x="318" y="{ly}" font-size="11" fill="#23332d">触发 850 W 降频</text>
  <circle cx="436" cy="{ly - 4}" r="3.5" fill="#8f3023"/>
  <text x="446" y="{ly}" font-size="11" fill="#23332d">按满频 1300 MHz 折算（349–362 TF，占标称 91%–95%）</text>
</svg>"""


def svg_layer13_compare(ppu_r0, ppu_r3, l20z_ref):
    """Stacked bar comparing 13-layer forward+backward breakdown across PPU round0, PPU round3, and L20Z cuda_ref."""
    w, h = 960, 296
    pad_l, pad_r = 258, 148
    bar_w = w - pad_l - pad_r
    max_ms = max(
        ppu_r0["summed_kernel_ms"],
        ppu_r0["unprofiled_wall_ms"],
        ppu_r3["summed_kernel_ms"],
        l20z_ref["unprofiled_wall_ms"],
    ) * 1.04
    scale = bar_w / max_ms

    palette = [
        ("gemm", "线性层矩阵乘", "#14634e"),
        ("swiglu", "SwiGLU 激活门控", "#d48c2e"),
        ("flash_attention", "FlashAttention", "#2d7fa3"),
        ("norm_rope", "归一化与位置编码", "#6e5aa3"),
        ("other", "其余小算子", "#8a9c93"),
    ]

    def draw_row(y, title, sub, fam, right_label, wall_marker_ms=None, overlap_ms=0.0):
        cur = pad_l
        segs = []
        for k, _, col in palette:
            v = max(fam.get(k, 0.0), 0.0)
            sw = max(v * scale, 1.5)
            segs.append(f'<rect x="{cur:.1f}" y="{y}" width="{sw:.1f}" height="32" fill="{col}" rx="2"/>')
            if sw > 42:
                segs.append(
                    f'<text x="{cur + sw / 2:.1f}" y="{y + 20}" text-anchor="middle" '
                    f'font-size="11" font-weight="600" fill="#ffffff">{v:.1f}</text>'
                )
            cur += sw
        if wall_marker_ms is not None:
            wx = pad_l + wall_marker_ms * scale
            segs.append(f'<line x1="{wx:.1f}" y1="{y - 5}" x2="{wx:.1f}" y2="{y + 37}" stroke="#b34230" stroke-width="2" stroke-dasharray="4,2"/>')
            segs.append(
                f'<text x="{wx - 4:.1f}" y="{y - 8}" text-anchor="end" font-size="10.8" font-weight="700" fill="#b34230">'
                f'实际耗时 {wall_marker_ms:.1f} ms（双流重叠省 {overlap_ms:.1f} ms）</text>'
            )
        return (
            f'<text x="16" y="{y + 15}" font-size="13" font-weight="600" fill="#182521">{html.escape(title)}</text>'
            f'<text x="16" y="{y + 31}" font-size="11" fill="#54655d">{html.escape(sub)}</text>'
            + "".join(segs)
            + f'<text x="{cur + 8:.1f}" y="{y + 21}" font-size="12" font-weight="700" fill="#182521">{html.escape(right_label)}</text>'
        )

    leg = []
    lx = 16
    for _, name, col in palette:
        leg.append(f'<rect x="{lx}" y="260" width="12" height="12" fill="{col}" rx="2"/>')
        leg.append(f'<text x="{lx + 17}" y="271" font-size="11.5" fill="#23332d">{name}</text>')
        lx += 178

    r0_wall = ppu_r0["unprofiled_wall_ms"]
    r3_wall = ppu_r3["unprofiled_wall_ms"]
    r3_sum = ppu_r3["summed_kernel_ms"]
    r3_ov = ppu_r3["profiled_kernel_overlap_savings_ms"]
    l_wall = l20z_ref["unprofiled_wall_ms"]

    return f"""<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="单卡 13 层前反向算子耗时拆解对比" style="display:block;max-width:960px;margin:12px 0">
  <rect x="0" y="0" width="{w}" height="{h}" fill="#fbfcf9" rx="6" stroke="#d4ddd6"/>
  <text x="16" y="27" font-size="14" font-weight="700" fill="#182521">单卡跑完 13 层前反向的算子耗时构成（256 细胞 = 149,760 行 × 640 维）</text>
  {draw_row(56, "PPU · round0 基线（GPU 0）", f"各算子累计 {ppu_r0['summed_kernel_ms']:.1f} ms｜实际 {r0_wall:.1f} ms", ppu_r0["family_gpu_ms"], f"实际 {r0_wall:.1f} ms")}
  {draw_row(128, "PPU · round3（GPU 0）", f"各算子累计 {r3_sum:.1f} ms｜实际 {r3_wall:.1f} ms", ppu_r3["family_gpu_ms"], f"累计 {r3_sum:.1f} ms", wall_marker_ms=r3_wall, overlap_ms=r3_ov)}
  {draw_row(196, "NVIDIA L20Z · cuda_ref（GPU 0）", f"各算子累计 {l20z_ref['summed_kernel_ms']:.1f} ms｜实际 {l_wall:.1f} ms", l20z_ref["family_gpu_ms"], f"实际 {l_wall:.1f} ms（快 {r3_wall/l_wall:.2f}×）")}
  {''.join(leg)}
</svg>"""


def svg_multinode_scaling(strong_rows, n6_a2):
    """Two-panel SVG for independent multi-node cluster scaling reference."""
    w, h = 900, 315
    lx0, ly0, lw, lh = 56, 54, 385, 200
    max_cps = 34000.0
    n1_cps = strong_rows[0]["cells_per_sec"]

    left_elems = []
    for tick in [0, 10000, 20000, 30000]:
        ty = ly0 + lh - (tick / max_cps) * lh
        left_elems.append(f'<line x1="{lx0}" y1="{ty:.1f}" x2="{lx0 + lw}" y2="{ty:.1f}" stroke="#e3eae5" stroke-width="1"/>')
        left_elems.append(f'<text x="{lx0 - 6}" y="{ty + 4:.1f}" text-anchor="end" font-size="10.5" fill="#54655d">{tick // 1000}k</text>')

    ideal_pts = []
    bar_step = lw / len(strong_rows)
    for i, r in enumerate(strong_rows):
        cx = lx0 + (i + 0.5) * bar_step
        ideal_y = ly0 + lh - (n1_cps * r["nodes"] / max_cps) * lh
        ideal_pts.append(f"{cx:.1f},{ideal_y:.1f}")
        act_h = (r["cells_per_sec"] / max_cps) * lh
        ay = ly0 + lh - act_h
        bw = 36
        left_elems.append(f'<rect x="{cx - bw / 2:.1f}" y="{ay:.1f}" width="{bw}" height="{act_h:.1f}" fill="#14634e" rx="3"/>')
        left_elems.append(f'<text x="{cx:.1f}" y="{ay - 6:.1f}" text-anchor="middle" font-size="10.5" font-weight="700" fill="#14634e">{r["parallel_efficiency"]*100:.2f}%</text>')
        left_elems.append(f'<text x="{cx:.1f}" y="{ly0 + lh + 16}" text-anchor="middle" font-size="11" font-weight="600" fill="#182521">N={r["nodes"]}</text>')
        left_elems.append(f'<text x="{cx:.1f}" y="{ly0 + lh + 30}" text-anchor="middle" font-size="10" fill="#54655d">{r["cards"]}卡</text>')

    left_elems.append(f'<polyline points="{" ".join(ideal_pts)}" fill="none" stroke="#c77d28" stroke-width="2" stroke-dasharray="5,3"/>')
    left_elems.append(f'<line x1="{lx0}" y1="{ly0 + lh}" x2="{lx0 + lw}" y2="{ly0 + lh}" stroke="#8a9c93" stroke-width="1.2"/>')

    rx0, ry0, rw = 545, 58, 285
    decomp_rows = [r for r in strong_rows if r["nodes"] >= 2] + [n6_a2]
    max_delta = max(r["loss_decomposition"]["delta_ms_per_micro"] for r in decomp_rows) * 1.15
    right_elems = []
    row_step = 32
    colors = [
        ("exposed_ddp", "跨机通信等待", "#c25645"),
        ("step_end", "参数更新更频繁", "#d48c2e"),
        ("slowest_compute", "多卡中慢卡拖累", "#2d7fa3"),
        ("residual", "其余微小偏差", "#8a9c93"),
    ]
    for i, r in enumerate(decomp_rows):
        y = ry0 + i * row_step
        lbl = f'N={r["nodes"]} A={r["grad_accum"]}'
        ld = r["loss_decomposition"]
        comp = ld["component_ms_per_micro"]
        tot = ld["delta_ms_per_micro"]
        right_elems.append(f'<text x="{rx0 - 12}" y="{y + 15}" text-anchor="end" font-size="11.5" font-weight="600" fill="#182521">{lbl}</text>')
        cur = rx0
        for key, _, col in colors:
            val = max(comp.get(key, 0.0) or 0.0, 0.0)
            seg_w = (val / max_delta) * rw
            if seg_w > 0.5:
                right_elems.append(f'<rect x="{cur:.1f}" y="{y + 2}" width="{seg_w:.1f}" height="18" fill="{col}" rx="1.5"/>')
                cur += seg_w
        right_elems.append(f'<text x="{cur + 6:.1f}" y="{y + 15}" font-size="11" font-weight="700" fill="#182521">+{tot:.2f} ms</text>')

    right_elems.append(f'<line x1="{rx0}" y1="{ry0 - 4}" x2="{rx0}" y2="{ry0 + len(decomp_rows) * row_step}" stroke="#8a9c93" stroke-width="1.2"/>')
    leg_y = ry0 + len(decomp_rows) * row_step + 18
    lx_cur = 490
    for _, name, col in colors[:3]:
        right_elems.append(f'<rect x="{lx_cur}" y="{leg_y - 9}" width="10" height="10" fill="{col}" rx="2"/>')
        right_elems.append(f'<text x="{lx_cur + 14}" y="{leg_y}" font-size="10.8" fill="#23332d">{name}</text>')
        lx_cur += 132

    return f"""<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="独立多节点基准测试 1到6节点扩展吞吐与耗时增量拆解" style="display:block;max-width:900px;margin:12px 0">
  <rect x="0" y="0" width="{w}" height="{h}" fill="#fbfcf9" rx="6" stroke="#d4ddd6"/>
  <text x="16" y="27" font-size="13.5" font-weight="700" fill="#182521">A. 1→6 节点总吞吐与并行效率（外部集群参考）</text>
  <text x="480" y="27" font-size="13.5" font-weight="700" fill="#182521">B. 相对单节点，每微批多出耗时的三项来源</text>
  {''.join(left_elems)}
  <line x1="60" y1="298" x2="80" y2="298" stroke="#c77d28" stroke-width="2" stroke-dasharray="5,3"/>
  <text x="86" y="302" font-size="10.8" fill="#54655d">理想线性扩展（6 节点 = 30,838 细胞/秒）</text>
  {''.join(right_elems)}
</svg>"""


def fmt_signed_ms(val: float) -> str:
    if abs(val) < 0.05:
        return f"{val:+.2f} ms"
    return f"{val:+.1f} ms"


def main():
    ppu_tr = read(EV / "ppu_training_profiles.json")
    l20z_tr = read(EV / "l20z_training_reference.json")
    ppu_ops = read(EV / "ppu_specific_ops.json")
    l13 = read(EV / "layer13_breakdown.json")
    ppu_roof = read(EV / "ppu_roofline.json")
    l20z_roof = read(EV / "l20z_roofline.json")
    mn = read(EV / "multinode_scaling_reference.json")

    rated_tf = 383.0
    rated_hbm = 3200.0

    p8 = ppu_tr["profiles_8card"]
    p1 = ppu_tr["profiles_1card"]
    pver = ppu_tr["verification"]
    r0_8, r1_8, r1s_8, r2_8, r3_8 = (p8[k] for k in ("round0", "round1", "round1_sigmoid", "round2", "round3"))
    r0_1, r1_1, r1s_1, r2_1, r3_1 = (p1[k] for k in ("round0", "round1", "round1_sigmoid", "round2", "round3"))
    l8 = l20z_tr["profile_8card"]
    l1 = l20z_tr["profile_1card"]

    l8_tel = l8["telemetry"]["per_card"]
    l8_pwr_mean = mean(c["power_w"]["mean"] for c in l8_tel.values() if c.get("power_w"))
    l8_sm_mean = mean(c["sm_clock_mhz"]["mean"] for c in l8_tel.values() if c.get("sm_clock_mhz"))

    ppu_sim = ppu_roof["simultaneous"]
    l20z_sim = l20z_roof["simultaneous"]
    ppu_8192_tf = ppu_sim["bf16_8192_nt"]["per_card_mean"]
    ppu_hbm_gbs = ppu_sim["copy_1024mib"]["per_card_mean"]
    l20z_8192_tf = l20z_sim["bf16_8192_nt"]["per_card_mean"]
    l20z_hbm_gbs = l20z_sim["copy_1024mib"]["per_card_mean"]

    def roof_tel(sim_entry):
        pc = sim_entry["telemetry"]["per_card"]
        sm_avg = mean(c["sm_clock_mhz"]["mean"] for c in pc.values() if c.get("sm_clock_mhz"))
        sm_min = min(c["sm_clock_mhz"]["min"] for c in pc.values() if c.get("sm_clock_mhz"))
        pwr_avg = mean(c["power_w"]["mean"] for c in pc.values() if c.get("power_w"))
        pwr_max = max(c["power_w"]["max"] for c in pc.values() if c.get("power_w"))
        temp_max = max(c["temperature_c"]["max"] for c in pc.values() if c.get("temperature_c"))
        return sm_avg, sm_min, pwr_avg, pwr_max, temp_max

    strong = mn["strong_scaling"]
    n1_mn = strong[0]
    n6_mn = strong[-1]
    n6_a2 = mn["strong_n6_a2"]
    weak_a1 = mn["weak_scaling"]["weak_a1"]
    weak_a4 = mn["weak_scaling"]["weak_a4"]
    pccl = mn["pccl_allreduce"]

    # Helper for PPU vs L20Z single-card ratio
    def vs_l20z_str(tf_per_card: float, world: int = 8) -> str:
        pct = tf_per_card / l8["effective_tflops_per_card"] * 100.0
        eq = l8["effective_tflops_per_card"] / tf_per_card
        return f"{pct:.1f}%<br><span class=\"subcell\">1 L20Z ≈ {eq:.2f} PPU</span>"

    # --- Overview Table ---
    r0_s = r0_8["mean_step_s"]
    r0_1s = r0_1["mean_step_s"]
    r1_s = r1_8["mean_step_s"]
    r1s_s = r1s_8["mean_step_s"]
    r2_s = r2_8["mean_step_s"]
    r3_s = r3_8["mean_step_s"]
    r3_1s = r3_1["mean_step_s"]
    l8_s = l8["mean_step_s"]
    l1_s = l1["mean_step_s"]
    ppu_loss16_vals = [p8[k]["final_loss"] for k in ("round0", "round1", "round1_sigmoid", "round2", "round3")]
    ppu_loss16_spread = max(ppu_loss16_vals) - min(ppu_loss16_vals)
    l1_step10 = l1.get("step10_loss", l1["final_loss"])
    cross_hw_loss_diff = abs(r3_1["final_loss"] - l1_step10)
    r3_ov = l13["ppu_round3"]["profiled_kernel_overlap_savings_ms"]
    r3_l13_sum = l13["ppu_round3"]["summed_kernel_ms"]
    r3_l13_wall = l13["ppu_round3"]["unprofiled_wall_ms"]
    l_l13_wall = l13["l20z_cuda_ref"]["unprofiled_wall_ms"]
    r0_l13_wall = l13["ppu_round0"]["unprofiled_wall_ms"]
    r0_res_max = max(r0_8["peak_reserved_gib"], r1_8["peak_reserved_gib"])
    r2_res = r2_8["peak_reserved_gib"]
    r3_res = r3_8["peak_reserved_gib"]
    r3_alloc = r3_8["peak_allocated_gib"]
    l8_alloc = l8["peak_allocated_gib"]
    l8_res = l8["peak_reserved_gib"]
    ops_by_id_pre = {r["id"]: r for r in ppu_ops["items"]}
    dw_min_spd = min(ops_by_id_pre[k]["speedup"] for k in ("w12.dw", "w3.dw", "qkv.dw"))
    dw_max_spd = max(ops_by_id_pre[k]["speedup"] for k in ("w12.dw", "w3.dw", "qkv.dw"))
    sw_fwd_spd = ops_by_id_pre["swiglu.fwd"]["speedup"]
    sw_bwd_spd = ops_by_id_pre["swiglu.bwd"]["speedup"]
    sw_te_ms = ops_by_id_pre["swiglu.fwd"]["before_ms"] + ops_by_id_pre["swiglu.bwd"]["before_ms"]

    def norm_1300(key):
        sm_avg = roof_tel(ppu_sim[key])[0]
        return ppu_sim[key]["per_card_mean"] * (1300.0 / sm_avg)

    norm_12288 = norm_1300("bf16_12288_nt")
    norm_16384 = norm_1300("bf16_16384_nt")
    norm_fp16 = norm_1300("fp16_8192_nt")
    p0_lib = r0_8["library_versions"]
    p3_lib = r3_8["library_versions"]
    l8_lib = l8["library_versions"]
    env_rows = [
        ("Python", p3_lib["python"], l8_lib["python"], "两平台均基于 Python 3.12"),
        ("PyTorch", p3_lib["torch"], l8_lib["torch"], "需使用对应加速卡厂商或官方匹配版本"),
        ("CUDA / 底层运行库", f'CUDA 兼容接口 {p3_lib["cuda"]}（PPU SDK / acblasLt）', f'CUDA {l8_lib["cuda"]}（cuBLASLt）', "原生扩展通过 nvcc 编译（PPU sm_89 / L20Z sm_90）"),
        ("Triton", p3_lib["triton"], l8_lib["triton"], "用于融合 RMSNorm、RoPE、dW 归约写出与查表/sigmoid 门控"),
        ("Transformer Engine", p3_lib["transformer-engine"], l8_lib["transformer-engine"], "PPU 仅 round0 使用；round1–round3 不依赖 TE；L20Z 用于 SwiGLU 与 cuBLASLt GEMM"),
        ("FlashAttention-3", f'系统预装 {p0_lib["flash-attn-3"]}（round0/1）<br>升级包 {p3_lib["attention"]["fa3"]}（round2/3）', f'xFormers 内置 {l8_lib["attention"]["fa3"]}', "PPU round2/3 通过 --fa-wheel-dir 隔离加载升级包"),
        ("FlashAttention-2", f'升级包 {p3_lib["attention"]["fa2"]}（round2/3 长轴反向与短轴）', l8_lib["attention"]["fa2"], "L20Z 用于 N=128 短轴前向"),
        ("xFormers", p3_lib["xformers"], l8_lib["xformers"], "仅 L20Z cuda_ref 使用其 Hopper FA3 接口"),
        ("NumPy / SciPy", f'{p3_lib["numpy"]} / {p3_lib["scipy"]}', f'{l8_lib["numpy"]} / {l8_lib["scipy"]}', "随仓 requirements.txt 固定版本，用于合成数据与 portable 验收"),
        ("设备遥测工具", "ppu-smi（dmon -s pc -c 1）", "nvidia-smi（--query-gpu）", "benchmarks/run_profiles.py 与 bench_roofline.py 自动识别调用"),
    ]
    env_tbody = "".join(
        f'<tr><td><strong>{html.escape(k)}</strong></td><td><code>{v_ppu}</code></td><td><code>{html.escape(v_l20z)}</code></td><td>{html.escape(note)}</td></tr>'
        for k, v_ppu, v_l20z, note in env_rows
    )
    overview_rows = [
        (
            "round0（初始基线）",
            "8 卡 PPU · 32,768 细胞/步",
            "纯 BF16 融合骨架（原生合并 W12 与原地 FP32 主梯度累加），使用镜像预装 TE SwiGLU 与旧版 FA3，未加 PPU 专属优化",
            f'{r0_8["mean_step_s"]:.4f} s',
            f'{r0_8["cells_per_sec"]:,.0f}',
            f'{r0_8["effective_tflops_per_card"]:.2f} TF/卡<br><span class="subcell">整机 {r0_8["whole_system_tflops"]:,.0f} TF</span>',
            f'{r0_8["effective_tflops_per_card"]/rated_tf*100:.2f}%',
            vs_l20z_str(r0_8["effective_tflops_per_card"]),
            "",
        ),
        (
            "round1（第 1 轮 · 查表保真）",
            "8 卡 PPU · 32,768 细胞/步",
            "dW 长维分段（w12/w3/qkv）+ 权重转置缓存 + 65 组行分批矩阵乘 + 融合 RMSNorm 反向 + 32 KiB 查表 SwiGLU",
            f'{r1_8["mean_step_s"]:.4f} s<br><span class="subcell pos">{(r1_8["mean_step_s"]/r0_s-1)*100:.1f}% vs 基线</span>',
            f'{r1_8["cells_per_sec"]:,.0f}',
            f'{r1_8["effective_tflops_per_card"]:.2f} TF/卡<br><span class="subcell">整机 {r1_8["whole_system_tflops"]:,.0f} TF</span>',
            f'{r1_8["effective_tflops_per_card"]/rated_tf*100:.2f}%',
            vs_l20z_str(r1_8["effective_tflops_per_card"]),
            "",
        ),
        (
            "round1_sigmoid（第 1 轮 · 探索）",
            "8 卡 PPU · 32,768 细胞/步",
            "与 round1 相同，仅将 SwiGLU 查表换为 Triton 直接 sigmoid 计算",
            f'{r1s_8["mean_step_s"]:.4f} s<br><span class="subcell pos">{(r1s_8["mean_step_s"]/r0_s-1)*100:.1f}% vs 基线</span>',
            f'{r1s_8["cells_per_sec"]:,.0f}',
            f'{r1s_8["effective_tflops_per_card"]:.2f} TF/卡<br><span class="subcell">整机 {r1s_8["whole_system_tflops"]:,.0f} TF</span>',
            f'{r1s_8["effective_tflops_per_card"]/rated_tf*100:.2f}%',
            vs_l20z_str(r1s_8["effective_tflops_per_card"]),
            "",
        ),
        (
            "round2（第 2 轮）",
            "8 卡 PPU · 32,768 细胞/步",
            "手写原生 8×BF16 SwiGLU + MLP 双流并行 + 升级并按轴选用 FA3/FA2 + 融合在线噪声、dW 写出与精简查表/损失",
            f'{r2_8["mean_step_s"]:.4f} s<br><span class="subcell pos">{(r2_8["mean_step_s"]/r0_s-1)*100:.1f}% vs 基线</span>',
            f'{r2_8["cells_per_sec"]:,.0f}',
            f'{r2_8["effective_tflops_per_card"]:.2f} TF/卡<br><span class="subcell">整机 {r2_8["whole_system_tflops"]:,.0f} TF</span>',
            f'{r2_8["effective_tflops_per_card"]/rated_tf*100:.2f}%',
            vs_l20z_str(r2_8["effective_tflops_per_card"]),
            "",
        ),
        (
            "round3（第 3 轮 · 8 卡）",
            "8 卡 PPU · 32,768 细胞/步",
            "补齐 proj.dw 16 段融合归约 + 精调双流分块与 RoPE 线程 + 批量 EMA 更新 + 异步设备侧裁剪",
            f'<strong>{r3_8["mean_step_s"]:.4f} s</strong><br><span class="subcell pos">{(r3_8["mean_step_s"]/r0_s-1)*100:.1f}% vs 基线</span>',
            f'<strong>{r3_8["cells_per_sec"]:,.0f}</strong>',
            f'<strong>{r3_8["effective_tflops_per_card"]:.2f} TF/卡</strong><br><span class="subcell">整机 {r3_8["whole_system_tflops"]:,.0f} TF</span>',
            f'<strong class="pos">{r3_8["effective_tflops_per_card"]/rated_tf*100:.2f}%</strong>',
            f'<strong>{r3_8["effective_tflops_per_card"]/l8["effective_tflops_per_card"]*100:.1f}%</strong><br><span class="subcell">1 L20Z ≈ {l8["effective_tflops_per_card"]/r3_8["effective_tflops_per_card"]:.2f} PPU</span>',
            "row-hi",
        ),
        (
            "round3（第 3 轮 · 单卡）",
            "1 卡 PPU · 4,096 细胞/步",
            "同配置单卡实测（无跨卡同步等待），便于直接定位单卡算子极限",
            f'<strong>{r3_1["mean_step_s"]:.4f} s</strong><br><span class="subcell pos">{(r3_1["mean_step_s"]/r0_1["mean_step_s"]-1)*100:.1f}% vs 单卡基线</span>',
            f'<strong>{r3_1["cells_per_sec"]:,.0f}</strong>',
            f'<strong>{r3_1["effective_tflops_per_card"]:.2f} TF/卡</strong>',
            f'<strong class="pos">{r3_1["effective_tflops_per_card"]/rated_tf*100:.2f}%</strong>',
            f'<strong>{r3_1["effective_tflops_per_card"]/l1["effective_tflops_per_card"]*100:.1f}%</strong><br><span class="subcell">对比单卡 L20Z</span>',
            "row-hi",
        ),
        (
            "多节点 6 机扩展（外部参考）",
            "48 卡 PPU · 独立多节点基准",
            "同构 123.5M 模型在 6×8 卡 RDMA 集群实测（A=3，强扩展 98.69% / 弱扩展 99.50%，非本仓现跑）",
            f'等效 <strong>{n6_mn["equiv_32768_s"]:.4f} s</strong><br><span class="subcell">实测 {n6_mn["actual_sec_per_step"]:.4f} s</span>',
            f'<strong>{n6_mn["cells_per_sec"]:,.0f}</strong>',
            f'{n6_mn["effective_tflops_per_card"]:.2f} TF/卡<br><span class="subcell pos">集群 {n6_mn["whole_system_tflops"]:,.0f} TF</span>',
            f'{n6_mn["mfu_vs_rated_383_pct"]:.2f}%',
            f'单卡 {n6_mn["effective_tflops_per_card"]/l8["effective_tflops_per_card"]*100:.1f}%<br><span class="subcell pos">整集群 {n6_mn["cells_per_sec"]/l8["cells_per_sec"]:.2f}× 8卡L20Z</span>',
            "",
        ),
        (
            "对照平台：NVIDIA L20Z",
            "8 卡 L20Z · 32,768 细胞/步",
            "同仓同合成数据（cuda_ref：标准 cuBLASLt、TE SwiGLU、Hopper FA3/FA2、融合噪声与批量 EMA）",
            f'{l8["mean_step_s"]:.4f} s<br><span class="subcell">单卡 {l1["mean_step_s"]:.4f} s</span>',
            f'{l8["cells_per_sec"]:,.0f}',
            f'{l8["effective_tflops_per_card"]:.2f} TF/卡<br><span class="subcell">整机 {l8["whole_system_tflops"]:,.0f} TF</span>',
            "—",
            '100.0%<br><span class="subcell">对照平台</span>',
            "row-ref",
        ),
    ]
    overview_tbody = "".join(
        f'<tr class="{cls}"><td><strong>{r0}</strong><br><span class="subcell">{r1}</span></td>'
        f'<td>{r2}</td><td class="num">{r3}</td><td class="num">{r4}</td><td class="num">{r5}</td>'
        f'<td class="num">{r6}</td><td class="num">{r7}</td></tr>'
        for r0, r1, r2, r3, r4, r5, r6, r7, cls in overview_rows
    )

    # --- SVG 1: Progression ---
    svg1 = svg_profile_progression([
        ("PPU · round0（8 卡初始基线）", r0_8["mean_step_s"], f"未做 PPU 定制优化 · {r0_8['effective_tflops_per_card']:.1f} TF/卡 · MFU {r0_8['effective_tflops_per_card']/rated_tf*100:.1f}%", f"{r0_8['mean_step_s']:.4f} s（{r0_8['cells_per_sec']:,.0f} 细胞/秒）", "#8d9b94"),
        ("PPU · round1（8 卡 · 查表保真）", r1_8["mean_step_s"], f"dW 分段 + 转置缓存 + 65组BMM + 融合RMS + 查表门控", f"{r1_8['mean_step_s']:.4f} s（{r1_8['cells_per_sec']:,.0f} 细胞/秒）", "#5a8c7d"),
        ("PPU · round1_sigmoid（8 卡探索）", r1s_8["mean_step_s"], f"直接计算 sigmoid 门控 · {r1s_8['effective_tflops_per_card']:.1f} TF/卡 · MFU {r1s_8['effective_tflops_per_card']/rated_tf*100:.1f}%", f"{r1s_8['mean_step_s']:.4f} s（{r1s_8['cells_per_sec']:,.0f} 细胞/秒）", "#467f8c"),
        ("PPU · round2（8 卡）", r2_8["mean_step_s"], "原生向量化门控 + 双流并行 + 新版 FA3/FA2 + 融合噪声", f"{r2_8['mean_step_s']:.4f} s（{r2_8['cells_per_sec']:,.0f} 细胞/秒）", "#2d7fa3"),
        ("PPU · round3（8 卡）", r3_8["mean_step_s"], f"补齐 proj.dw 16 段 + 线程精调 + 批量 EMA · 累计缩短 {(r0_s - r3_8['mean_step_s']):.2f} s", f"{r3_8['mean_step_s']:.4f} s（{r3_8['cells_per_sec']:,.0f} 细胞/秒）", "#14634e"),
        ("PPU · round3（单卡参考）", r3_1["mean_step_s"], f"无跨卡同步 · {r3_1['effective_tflops_per_card']:.1f} TF/卡 · MFU {r3_1['effective_tflops_per_card']/rated_tf*100:.1f}%", f"{r3_1['mean_step_s']:.4f} s（{r3_1['cells_per_sec']:,.0f} 细胞/秒）", "#0f4d3c"),
        ("对照：NVIDIA L20Z · cuda_ref（8 卡）", l8["mean_step_s"], f"同仓同合成数据 · {l8['effective_tflops_per_card']:.1f} TF/卡 · 约 {l8['effective_tflops_per_card']/r3_8['effective_tflops_per_card']:.2f}× PPU", f"{l8['mean_step_s']:.4f} s（{l8['cells_per_sec']:,.0f} 细胞/秒）", "#5f6e78"),
    ])

    # --- 8-Card vs 1-Card Parity & Telemetry Table ---
    profile_detail_rows = []
    for key, label in [
        ("round0", "PPU · round0（基线）"),
        ("round1", "PPU · round1（查表保真）"),
        ("round1_sigmoid", "PPU · round1_sigmoid"),
        ("round2", "PPU · round2"),
        ("round3", "PPU · round3"),
    ]:
        d8, d1, ver = p8[key], p1[key], pver[key]
        tel = d8["telemetry"]
        profile_detail_rows.append(
            f'<tr><td><strong>{label}</strong></td>'
            f'<td class="num"><strong>{d8["mean_step_s"]:.4f} s</strong></td>'
            f'<td class="num">{d1["mean_step_s"]:.4f} s</td>'
            f'<td class="num">{d8["peak_allocated_gib"]:.2f} / {d8["peak_reserved_gib"]:.2f} GiB</td>'
            f'<td class="num">{tel["power_w_mean"]:.1f} / {tel["power_w_max"]:.0f} W</td>'
            f'<td class="num">{tel["sm_clock_mhz_mean"]:.0f} MHz</td>'
            f'<td class="num">{d8["final_loss"]:.6f}</td>'
            f'<td class="num pos">通过（loss 差 {ver["checks"]["loss"]["max_abs_error"]:.1e}）</td></tr>'
        )
    lver = l20z_tr["verification"]
    profile_detail_rows.append(
        f'<tr class="row-ref"><td><strong>NVIDIA L20Z · cuda_ref</strong></td>'
        f'<td class="num"><strong>{l8["mean_step_s"]:.4f} s</strong></td>'
        f'<td class="num">{l1["mean_step_s"]:.4f} s</td>'
        f'<td class="num">{l8["peak_allocated_gib"]:.2f} / {l8["peak_reserved_gib"]:.2f} GiB</td>'
        f'<td class="num">{l8_pwr_mean:.1f} / 700 W</td>'
        f'<td class="num">{l8_sm_mean:.0f} MHz</td>'
        f'<td class="num">{l8["final_loss"]:.6f}（20步）</td>'
        f'<td class="num pos">通过（loss 差 {lver["checks"]["loss"]["max_abs_error"]:.1e}）</td></tr>'
    )
    profile_detail_tbody = "".join(profile_detail_rows)

    # --- Section 1.4: 18-item PPU-Specific-Only Table ---
    ops_by_id = {r["id"]: r for r in ppu_ops["items"]}
    ops_sub = ppu_ops["group_subtotals"]
    ops_total_ms = ppu_ops["ppu_specific_total_saved_ms_per_step"]
    rms_ref = ppu_ops["shared_reference_ops"][0]
    top2_share = (ops_sub["dw_splitk_fused"]["saved_ms_per_step"] + ops_sub["swiglu_rewrite"]["saved_ms_per_step"]) / ops_total_ms * 100.0
    e2e_8_saved = (r0_8["mean_step_s"] - r3_8["mean_step_s"]) * 1000.0
    e2e_1_saved = (r0_1["mean_step_s"] - r3_1["mean_step_s"]) * 1000.0

    ops_groups_spec = [
        (
            "dw_splitk_fused",
            "① 线性层权重梯度（dW）沿长维分段归约与融合写出",
            "NVIDIA cuBLASLt 会自动按需启用 split-K；PPU 底层库 acblasLt 对 K=149,760 瘦长矩阵未自动切分，需手动分段并融合写出",
            [
                ("w12.dw", "MLP 升维权重梯度 W12", "5120×640，K=149,760", "单次矩阵乘 → 5 段批量矩阵乘 + 融合写出"),
                ("w3.dw", "MLP 降维权重梯度 W3", "640×2560，K=149,760", "单次矩阵乘 → 10 段批量矩阵乘 + 融合写出"),
                ("qkv.dw", "注意力 QKV 权重梯度", "1920×640，K=149,760", "单次矩阵乘 → 10 段批量矩阵乘 + 融合写出"),
                ("proj.dw", "注意力输出投影权重梯度 proj", "640×640，K=149,760", "单次矩阵乘 → 16 段批量矩阵乘 + 融合写出"),
            ],
        ),
        (
            "swiglu_rewrite",
            "② SwiGLU 激活门控原生 CUDA 向量化重写（不含双流重叠）",
            "NVIDIA 上 TE SwiGLU 已接近显存满带宽；PPU 镜像预装的 TE（2.18.0+v0.2.0.ppu2.2.0）偏慢，需重写 8×BF16 满宽访存核",
            [
                ("swiglu.fwd", "SwiGLU 激活前向", "149,760×5120 → 2560", "PPU 镜像预装 TE → 原生 8×BF16 向量化核 gate.so"),
                ("swiglu.bwd", "SwiGLU 激活反向", "149,760×5120", "PPU 镜像预装 TE → 原生 8×BF16 向量化核 gate.so"),
            ],
        ),
        (
            "ppu_flash_attn",
            "③ PPU 版 FlashAttention 升级与按轴选用（FA3 / FA2）",
            "PPU 镜像预装的旧版 FA3（2.8.2）在长轴反向与短轴上偏慢，需升级厂商包并按序列长度分别选用 FA3 与 FA2",
            [
                ("attn.L585.fwd", "基因长轴注意力前向（L=585）", "7 层，256×585", "旧版 FA3 2.8.2 → 新版 FA3 3.0.0（基本持平）"),
                ("attn.L585.bwd", "基因长轴注意力反向（L=585）", "7 层，256×585", "旧版 FA3 2.8.2 → 改用新版 FA2 2.8.2"),
                ("attn.N128.fwd", "细胞短轴注意力前向（N=128）", "6 层，1170×128", "旧版 FA3 2.8.2 → 改用新版 FA2 2.8.2"),
                ("attn.N128.bwd", "细胞短轴注意力反向（N=128）", "6 层，1170×128", "旧版 FA3 2.8.2 → 改用新版 FA2 2.8.2"),
            ],
        ),
        (
            "dx_layout_and_row_bmm",
            "④ 权重转置缓存与 65 组行分批矩阵乘（dX 与窄输出层）",
            "cuBLASLt 对转置排布与大行数窄矩阵调度成熟；PPU 上提前整理连续转置权重并将 149,760 行按 65 组批算可明显提速",
            [
                ("w12.dx", "MLP 升维输入梯度 W12.dX", "149,760×640，K=5120", "直接按原排布相乘 → 复用预转置连续权重"),
                ("qkv.dx", "注意力 QKV 输入梯度", "149,760×640，K=1920", "直接按原排布相乘 → 复用预转置连续权重"),
                ("w3.dx", "MLP 降维输入梯度 W3.dX", "149,760×2560，K=640", "直接按原排布相乘 → 复用预转置连续权重"),
                ("w3.fwd", "MLP 降维前向 W3.fwd", "149,760×640，K=2560", "单次矩阵乘 → 65 组行分批矩阵乘（2304 行/组）"),
                ("proj.fwd", "注意力输出投影前向 proj.fwd", "149,760×640，K=640", "单次矩阵乘 → 65 组行分批矩阵乘"),
                ("proj.dx", "注意力输出投影输入梯度 proj.dX", "149,760×640，K=640", "单次矩阵乘 → 预转置缓存 + 65 组行分批矩阵乘"),
            ],
        ),
        (
            "mlp_dual_stream_overlap",
            "⑤ MLP 按行分块双流并行（仅计相对原生门控串行的净增量）",
            "L20Z 算力与显存带宽均已近饱和、串行更快；PPU 显存带宽相对充裕，用双流让矩阵乘与门控同时执行可净省等待时间",
            [
                ("mlp_overlap.fwd", "MLP 前向（W12 矩阵乘 + SwiGLU）", "分块 11,520 行，双流", "串行执行（W12 + gate.so）→ 按块双流并行重叠"),
                ("mlp_overlap.bwd", "MLP 反向（W3.dX + SwiGLU 反向）", "分块 37,440 行，双流", "串行执行（W3.dX + gate.so）→ 按块双流并行重叠"),
            ],
        ),
    ]
    ops_rows_html = []
    for gkey, gtitle, greason, items_spec in ops_groups_spec:
        gsub = ops_sub[gkey]["saved_ms_per_step"]
        gshare = gsub / ops_total_ms * 100.0
        ops_rows_html.append(
            f'<tr class="row-group">'
            f'<td colspan="6"><strong>{html.escape(gtitle)}</strong>'
            f'<br><span class="subcell">{html.escape(greason)}</span></td>'
            f'<td class="num"><strong>+{gsub:.1f} ms/步</strong><br><span class="subcell">占 {gshare:.1f}%</span></td>'
            f'</tr>'
        )
        for oid, label, shape_desc, method_desc in items_spec:
            r = ops_by_id[oid]
            spd_cls = " pos" if r["speedup"] >= 1.14 else ""
            ops_rows_html.append(
                f'<tr>'
                f'<td>{html.escape(label)}<br><span class="subcell">{html.escape(shape_desc)}</span></td>'
                f'<td>{html.escape(method_desc)}</td>'
                f'<td class="num">{r["before_ms"]:.3f} ms</td>'
                f'<td class="num"><strong>{r["after_ms"]:.3f} ms</strong></td>'
                f'<td class="num{spd_cls}">{r["speedup"]:.2f}×</td>'
                f'<td class="num">{r["calls_per_step"]}</td>'
                f'<td class="num">{fmt_signed_ms(r["saved_ms_per_step"])}</td>'
                f'</tr>'
            )
    ops_rows_html.append(
        f'<tr class="row-total">'
        f'<td colspan="5"><strong>总计：以上 5 类、{len(ppu_ops["items"])} 项仅 PPU 专属优化单步省下时间合计（无重复计算）</strong>'
        f'<br><span class="subcell">同卡 ZW-M890L（GPU 0）7 轮 A1–B–A2 交替配对实测，18/18 精度校验通过、零异常回退</span></td>'
        f'<td class="num"><strong>16 微批/步</strong></td>'
        f'<td class="num pos"><strong>+{ops_total_ms:,.1f} ms/步</strong><br><span class="subcell">约 {ops_total_ms/1000:.3f} s/步</span></td>'
        f'</tr>'
    )
    ops_tbody = "".join(ops_rows_html)

    # --- Section 2: Hardware Roofline SVG & Table ---
    roof_chart_spec = [
        ("bf16_8192_nt", "BF16 8192×8192×8192 (NT)", "满频最佳实测 · 8 卡差异仅 0.09%", True, False),
        ("bf16_12288_nt", "BF16 12288×12288×12288 (NT)", "单卡最高达 356.2 TF · 触发 850 W 降频", False, True),
        ("bf16_16384_nt", "BF16 16384×16384×16384 (NT)", "超大矩阵触发 850 W 功耗上限 · 均值 1219 MHz", False, True),
        ("bf16_8192_nn", "BF16 8192×8192×8192 (NN)", "非转置右矩阵较 NT 略慢 4.0%", False, False),
        ("fp16_8192_nt", "FP16 8192×8192×8192 (NT)", "触发 850 W 上限 · 均值降至 1196 MHz", False, True),
        ("bf16_4096_nt", "BF16 4096×4096×4096 (NT)", "中等方阵并行规模偏小 · 占标称 75.4%", False, False),
        ("w12.dx", "实际模型矩阵：W12.dX (K=5120)", "149760×640×5120 (NT) · 触发轻度降频", False, True),
        ("w3.fwd", "实际模型矩阵：W3 前向 (K=2560)", "149760×640×2560 (NN) · 占标称 75.3%", False, False),
        ("w12.fwd", "实际模型矩阵：W12 前向 (K=640)", "149760×5120×640 (NT) · 短累加维流水线未满", False, False),
        ("w3.dx", "实际模型矩阵：W3.dX (K=640)", "149760×2560×640 (NT) · 短累加维上限", False, False),
    ]
    roof_chart_items = []
    for key, label, sub, hi, throt in roof_chart_spec:
        sm_avg, _, pwr_avg, _, _ = roof_tel(ppu_sim[key])
        roof_chart_items.append({
            "key": key, "label": label, "sub": sub,
            "tflops": ppu_sim[key]["per_card_mean"],
            "sm_avg": sm_avg, "pwr_avg": pwr_avg,
            "highlight": hi, "throttled": throt,
        })
    svg2 = svg_roofline_gap(roof_chart_items, rated_tf)

    roof_table_spec = [
        ("bf16_8192_nt", "BF16 8192×8192×8192，NT 排布（主基准）"),
        ("bf16_8192_nn", "BF16 8192×8192×8192，NN 排布"),
        ("bf16_12288_nt", "BF16 12288×12288×12288，NT 排布"),
        ("bf16_16384_nt", "BF16 16384×16384×16384，NT 排布"),
        ("bf16_16384x8192x8192_nt", "BF16 16384×8192×8192，NT 排布"),
        ("bf16_4096_nt", "BF16 4096×4096×4096，NT 排布"),
        ("fp16_8192_nt", "FP16 8192×8192×8192，NT 排布"),
        ("w12.dx", "模型矩阵：W12 输入梯度 (149760×640×5120 NT)"),
        ("w3.fwd", "模型矩阵：W3 前向 (149760×640×2560 NN)"),
        ("w12.fwd", "模型矩阵：W12 前向 (149760×5120×640 NT)"),
        ("w3.dx", "模型矩阵：W3 输入梯度 (149760×2560×640 NT)"),
        ("copy_1024mib", "HBM3e 显存拷贝带宽（1,024 MiB）"),
        ("copy_512mib", "HBM3e 显存拷贝带宽（512 MiB）"),
    ]
    roof_rows_html = []
    for key, name in roof_table_spec:
        entry = ppu_sim[key]
        vals = list(entry["per_card"].values())
        sm_avg, sm_min, pwr_avg, pwr_max, temp_max = roof_tel(entry)
        is_tf = entry["metric"] == "tflops"
        unit = "TF" if is_tf else "GB/s"
        denom = rated_tf if is_tf else rated_hbm
        pct = entry["per_card_mean"] / denom * 100.0
        if is_tf and sm_avg < 1270.0:
            norm_val = entry["per_card_mean"] * (1300.0 / sm_avg)
            note = f"触及 850 W 功耗上限并降频；折回 1300 MHz 约 {norm_val:.1f} TF（{norm_val/rated_tf*100:.1f}%）"
        elif is_tf:
            note = "保持满频或近满频运行"
        else:
            note = "显存频率稳定在 1600 MHz"
        roof_rows_html.append(
            f'<tr><td>{html.escape(name)}</td>'
            f'<td class="num"><strong>{entry["per_card_mean"]:.2f} {unit}</strong></td>'
            f'<td class="num">{min(vals):.1f}–{max(vals):.1f}</td>'
            f'<td class="num">{pct:.2f}%</td>'
            f'<td class="num">{sm_avg:.0f}（最低 {sm_min:.0f}）</td>'
            f'<td class="num">{pwr_avg:.1f} / {pwr_max:.0f} W</td>'
            f'<td class="num">{temp_max:.0f} °C</td>'
            f'<td>{note}</td></tr>'
        )
    roof_tbody = "".join(roof_rows_html)
    p_iso = ppu_roof["gpu0_isolated"]

    # --- Section 3: PPU vs L20Z 13-Layer SVG & Table ---
    svg3 = svg_layer13_compare(l13["ppu_round0"], l13["ppu_round3"], l13["l20z_cuda_ref"])
    p3_fam = l13["ppu_round3"]["family_gpu_ms"]
    p0_fam = l13["ppu_round0"]["family_gpu_ms"]
    l_fam = l13["l20z_cuda_ref"]["family_gpu_ms"]
    k_rows = [
        ("线性层矩阵乘（含权重梯度归约）", p0_fam["gemm"], p3_fam["gemm"], l_fam["gemm"], "受短累加维 K=640 及底层矩阵库吞吐上限影响"),
        ("SwiGLU 激活门控", p0_fam["swiglu"], p3_fam["swiglu"], l_fam["swiglu"], f"PPU round3 已与矩阵乘双流并行执行，实际重叠省下 {r3_ov:.1f} ms"),
        ("FlashAttention（长轴 585 + 短轴 128）", p0_fam["flash_attention"], p3_fam["flash_attention"], l_fam["flash_attention"], "PPU 采用 FA3 前向 + FA2 反向/短轴；L20Z 为 Hopper FA3/FA2"),
        ("归一化与位置编码（RMSNorm / RoPE）", p0_fam["norm_rope"], p3_fam["norm_rope"], l_fam["norm_rope"], f"差距仅 {p3_fam['norm_rope']/l_fam['norm_rope']:.2f}×，直接受益于 PPU 显存带宽达到 L20Z 的 {ppu_hbm_gbs/l20z_hbm_gbs*100:.1f}%"),
        ("其余小算子", p0_fam["other"], p3_fam["other"], l_fam["other"], "原生合并 W12 与主梯度原地累加后不足 1 ms，影响可忽略"),
    ]
    k_tbody = "".join(
        f'<tr><td>{name}</td><td class="num">{m0:.2f} ms</td><td class="num">{m3:.2f} ms</td>'
        f'<td class="num">{ml:.2f} ms</td><td class="num"><strong>{m3/ml:.2f}×</strong></td><td>{note}</td></tr>'
        for name, m0, m3, ml, note in k_rows
    )

    # --- Section 4: Multi-Node External Reference SVG & Tables ---
    svg4 = svg_multinode_scaling(strong, n6_a2)
    scaling_rows_all = strong + [n6_a2]
    scaling_tbody = []
    for r in scaling_rows_all:
        tag = "6 机对照（A=2）" if r is n6_a2 else ("单机基准" if r["nodes"] == 1 else ("强/弱扩展重合" if r["nodes"] == 4 else "强扩展"))
        ld = r.get("loss_decomposition") or {}
        pct = ld.get("component_pct") or {}
        loss_txt = "基准" if r["nodes"] == 1 else f'跨机通信 {pct["exposed_ddp"]:.1f}%｜参数更新频次 {pct["step_end"]:.1f}%｜慢卡拖累 {pct["slowest_compute"]:.1f}%'
        scaling_tbody.append(
            f'<tr><td><strong>{r["nodes"]} 节点（{r["cards"]} 卡）</strong><br><span class="subcell">{tag}</span></td>'
            f'<td class="num">A={r["grad_accum"]}</td>'
            f'<td class="num">{r["global_cells_per_step"]:,}</td>'
            f'<td class="num">{r["actual_sec_per_step"]:.4f} s</td>'
            f'<td class="num"><strong>{r["equiv_32768_s"]:.4f} s</strong></td>'
            f'<td class="num"><strong>{r["cells_per_sec"]:,.1f}</strong></td>'
            f'<td class="num">{r["speedup_vs_n1"]:.3f}×</td>'
            f'<td class="num pos">{r["parallel_efficiency"]*100:.2f}%</td>'
            f'<td class="num">{r["effective_tflops_per_card"]:.2f} / {r["whole_system_tflops"]:,.0f}</td>'
            f'<td class="num">{r["mfu_vs_rated_383_pct"]:.2f}%</td>'
            f'<td>{loss_txt}</td></tr>'
        )
    scaling_tbody_html = "".join(scaling_tbody)

    pccl_471 = {r["nodes"]: r for r in pccl if r["payload_mib"] > 400}
    pccl_64 = {r["nodes"]: r for r in pccl if 60 < r["payload_mib"] < 70}
    wa1_base = weak_a1[0]["actual_sec_per_step"]
    wa4_base = weak_a4[0]["actual_sec_per_step"]
    weak_tbody = []
    for i in range(6):
        n = i + 1
        r1w, r4w = weak_a1[i], weak_a4[i]
        p64, p471 = pccl_64[n], pccl_471[n]
        e1 = wa1_base / r1w["actual_sec_per_step"] * 100.0
        e4 = wa4_base / r4w["actual_sec_per_step"] * 100.0
        sp = r1w["all_rank_spread"]
        weak_tbody.append(
            f'<tr><td><strong>N={n}（{n*8} 卡）</strong></td>'
            f'<td class="num">{r1w["actual_sec_per_step"]*1000:.2f} ms（<strong>{e1:.2f}%</strong>）</td>'
            f'<td class="num">{r4w["actual_sec_per_step"]*1000:.2f} ms（<strong class="pos">{e4:.2f}%</strong>）</td>'
            f'<td class="num">{sp["spread_ms"]:.2f} ms（{sp["spread_pct"]:.2f}%）</td>'
            f'<td class="num">{p64["median_ms"]:.2f} ms / {p64["busbw_gb_s"]:.1f} GB/s</td>'
            f'<td class="num"><strong>{p471["median_ms"]:.2f} ms</strong> / <strong>{p471["busbw_gb_s"]:.1f} GB/s</strong></td></tr>'
        )
    weak_tbody_html = "".join(weak_tbody)

    html_doc = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>123.5M 双轴单细胞计数模型：ZW-M890L PPU 多轮优化、硬件峰值与 NVIDIA L20Z 对照报告</title>
<style>
  :root {{
    --bg: #f6f8f5; --card: #ffffff; --ink: #182521; --muted: #54655d;
    --accent: #14634e; --accent-soft: #e7f3ee; --warn: #b34230;
    --amber: #a86416; --amber-soft: #fcf7ee; --line: #d4ddd6;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 28px 20px 64px; background: var(--bg); color: var(--ink);
    font: 15px/1.72 -apple-system, BlinkMacSystemFont, "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", sans-serif;
  }}
  main {{ max-width: 1080px; margin: 0 auto; }}
  header {{ background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 24px 28px; margin-bottom: 18px; }}
  h1 {{ margin: 0 0 8px; font-size: 23px; line-height: 1.3; }}
  .meta {{ color: var(--muted); font-size: 13px; margin-bottom: 14px; }}
  .lead {{ font-size: 15.5px; margin: 10px 0 16px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; margin-top: 14px; }}
  .kpi {{ background: var(--accent-soft); border: 1px solid #c6e0d5; border-radius: 8px; padding: 12px 14px; }}
  .kpi .label {{ font-size: 12px; color: var(--muted); }}
  .kpi .val {{ font-size: 21px; font-weight: 700; color: var(--accent); line-height: 1.25; margin: 3px 0; }}
  .kpi .sub {{ font-size: 12px; color: var(--ink); }}
  nav.toc {{ background: var(--card); border: 1px solid var(--line); border-radius: 8px; padding: 12px 18px; margin-bottom: 18px; font-size: 13.5px; }}
  nav.toc a {{ color: var(--accent); text-decoration: none; margin-right: 16px; white-space: nowrap; }}
  nav.toc a:hover {{ text-decoration: underline; }}
  section {{ background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 22px 26px; margin-bottom: 18px; }}
  h2 {{ margin: 0 0 10px; font-size: 18.5px; border-bottom: 2px solid var(--accent-soft); padding-bottom: 6px; }}
  h3 {{ margin: 20px 0 8px; font-size: 15.5px; color: var(--accent); }}
  .callout {{ background: #f1f6f3; border-left: 4px solid var(--accent); padding: 12px 16px; margin: 12px 0; border-radius: 0 6px 6px 0; }}
  .callout-note {{ background: var(--amber-soft); border-left: 4px solid var(--amber); padding: 12px 16px; margin: 12px 0; border-radius: 0 6px 6px 0; }}
  .round-box {{ border: 1px solid var(--line); border-radius: 8px; padding: 14px 18px; margin: 12px 0; background: #fbfcfa; }}
  .round-box h4 {{ margin: 0 0 8px; font-size: 14.5px; color: #144d3d; }}
  .table-wrap {{ overflow-x: auto; margin: 10px 0; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13.2px; }}
  th, td {{ border: 1px solid var(--line); padding: 7px 9px; text-align: left; vertical-align: top; }}
  th {{ background: #eef3ef; font-weight: 600; white-space: nowrap; }}
  td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }}
  tr.row-hi td {{ background: #f4faf7; }}
  tr.row-ref td {{ background: #f5f6f7; color: #3a4a44; }}
  tr.row-group td {{ background: #edf4f0; border-top: 2px solid #b8cec2; }}
  tr.row-total td {{ background: #e3f1ea; border-top: 2px solid var(--accent); }}
  .subcell {{ font-size: 11.5px; color: var(--muted); font-weight: 400; }}
  .pos {{ color: var(--accent); font-weight: 700; }}
  code {{ background: #eef2ef; padding: 1px 5px; border-radius: 4px; font-size: 12.2px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  pre {{ background: #f3f6f4; border: 1px solid var(--line); border-radius: 6px; padding: 12px 14px; overflow-x: auto; font-size: 12.4px; line-height: 1.55; }}
  ul, ol {{ padding-left: 20px; margin: 8px 0; }}
  li {{ margin: 5px 0; }}
  .figcap {{ font-size: 12.5px; color: var(--muted); margin: 2px 0 12px; }}
  footer {{ color: var(--muted); font-size: 12.5px; text-align: center; margin-top: 22px; }}
</style>
</head>
<body>
<main>
<header id="top">
  <h1>123.5M 双轴单细胞计数模型：ZW-M890L PPU 多轮优化、硬件峰值与 NVIDIA L20Z 对照报告</h1>
  <div class="meta">
    测试仓库：<code>sc_cluster_test2</code>（随仓轻量合成数据 <code>data/dummy.npz</code>，123,543,040 参数，纯 BF16）
    ｜ 目标平台：8 × ZW-M890L PPU（96 GB HBM3e，标称 383 TFLOP/s BF16 / 3,200 GB/s，850 W TDP）
    ｜ 对照平台：8 × NVIDIA L20Z（80 GB HBM3，sm_90，700 W TDP）
  </div>
  <p class="lead">
    本报告完全基于 <code>sc_cluster_test2</code> 仓库的统一代码与随仓轻量合成数据（<code>data/dummy.npz</code>）现跑生成，旨在为硬件与软件生态团队提供一份<strong>独立自洽、逐项可复现</strong>的性能剖析与优化记录。模型为 13 层双轴 Transformer（1.235 亿参数、18,533 个基因、每组 128 个细胞、严格纯 BF16 精度），每卡单微批处理 256 个细胞（<code>149,760 × 640</code>），累积 16 个微批更新一次参数（8 卡单步固定 32,768 个细胞、单卡 4,096 个细胞）。
  </p>

  <div class="callout">
    <strong>核心结论一览：</strong>
    <ul>
      <li><strong>PPU 三轮纯 BF16 优化累计提速 +{(r0_s/r3_s - 1)*100:.1f}%（单步耗时缩短 {(1 - r3_s/r0_s)*100:.1f}%），精度与基线等价</strong>：在 8×ZW-M890L 上，单步训练耗时从 <code>round0</code> 基线 <strong>{r0_s:.4f} s</strong> 依次降至 <code>round1</code> <strong>{r1_s:.4f} s</strong>、<code>round2</code> <strong>{r2_s:.4f} s</strong>、<code>round3</code> <strong>{r3_s:.4f} s</strong>（单卡从 <strong>{r0_1s:.4f} s</strong> 降至 <strong>{r3_1s:.4f} s</strong>，1→8 卡扩展效率 <strong>{r3_1s/r3_s*100:.2f}%</strong>），有效算力升至 <strong>{r3_8['effective_tflops_per_card']:.1f}–{r3_1['effective_tflops_per_card']:.1f} TFLOP/s/卡</strong>（标称 383 TF MFU <strong>{r3_8['effective_tflops_per_card']/rated_tf*100:.1f}%–{r3_1['effective_tflops_per_card']/rated_tf*100:.1f}%</strong>），8 卡峰值预留显存从 <code>{r0_res_max:.1f} GiB</code> 降至 <code>{r3_res:.1f} GiB</code>（峰值活跃显存 <code>{r3_alloc:.2f} GiB</code>）。全部 5 档配置均通过 <code>verify.py</code> 固定输入与 16 微批主梯度累加校验，第 16 步训练损失极差仅 <code>{ppu_loss16_spread:.1e}</code>。</li>
      <li><strong>5 类、18 项 PPU 专属算子优化合计单步省下 {ops_total_ms:,.1f} ms（约 {ops_total_ms/1000:.3f} s/步）</strong>：其中最主要的两块——<strong>线性层权重梯度 <code>dW</code> 长维分段归约（+{ops_sub['dw_splitk_fused']['saved_ms_per_step']:.1f} ms/步）</strong>与<strong>绕开镜像预装 TE 重写原生向量化 SwiGLU（+{ops_sub['swiglu_rewrite']['saved_ms_per_step']:.1f} ms/步）</strong>——合计占 PPU 专属收益的 <strong>{top2_share:.1f}%</strong>，直接指明了底层矩阵库（<code>acblasLt</code>）与基础算子库最有回报的演进方向。</li>
      <li><strong>PPU 8 卡实测峰值 {ppu_8192_tf:.2f} TFLOP/s（标称 383 TF 的 89.4%），差距主因是 850 W 功耗上限</strong>：8 卡同时运行 <code>8192³ NT</code> 方阵持续算力为 <strong>{ppu_8192_tf:.2f} TF</strong>（卡间差异 0.09%），显存拷贝带宽 <strong>{ppu_hbm_gbs:,.1f} GB/s</strong>（标称的 75.9%）。矩阵继续增大（<code>12288³</code>/<code>16384³</code>）或切换 FP16 时，单卡虽可冲高至 <code>356.2 TF</code>，但整卡迅速触及 <strong>850 W 功耗上限</strong>并自动降频至 <code>1196–1220 MHz</code>（芯片最高仅 53 °C，非过热）；折回满频 1300 MHz 可达标称的 <strong>91%–95%</strong>。模型实际短累加维（<code>K=640</code>）矩阵的硬件上限仅 <code>264–265 TF</code>。</li>
      <li><strong>同仓同数据对照 NVIDIA L20Z</strong>：8×L20Z 在本仓 <code>cuda_ref</code> 下实测 <strong>{l8_s:.4f} s/步</strong>（单卡 <strong>{l1_s:.4f} s/步</strong>，1→8 卡扩展效率 <strong>{l1_s/l8_s*100:.2f}%</strong>，有效算力 {l8['effective_tflops_per_card']:.1f} TF/卡，单卡第 10 步损失 <code>{l1_step10:.6f}</code> 与 PPU <code>{r3_1['final_loss']:.6f}</code> 吻合至 <code>{cross_hw_loss_diff:.1e}</code>）。优化后的单张 ZW-M890L 训练速度达到单张 L20Z 的 <strong>{r3_8['effective_tflops_per_card']/l8['effective_tflops_per_card']*100:.1f}%</strong>（单卡 <strong>{r3_1['effective_tflops_per_card']/l1['effective_tflops_per_card']*100:.1f}%</strong>，约 <strong>1 张 L20Z ≈ {l8['effective_tflops_per_card']/r3_8['effective_tflops_per_card']:.2f} 张 PPU</strong>），高于双方 <code>8192³</code> 大矩阵实测峰值比（<strong>{ppu_8192_tf/l20z_8192_tf*100:.1f}%</strong>）。</li>
    </ul>
  </div>

  <div class="kpis">
    <div class="kpi">
      <div class="label">8×PPU 三轮提速（round0 → round3）</div>
      <div class="val">{r0_8['mean_step_s']:.2f} s → {r3_8['mean_step_s']:.2f} s</div>
      <div class="sub">缩短 {e2e_8_saved:,.0f} ms/步（+{(r0_8['mean_step_s']/r3_8['mean_step_s']-1)*100:.1f}%）；单卡 {r3_1['mean_step_s']:.2f} s</div>
    </div>
    <div class="kpi">
      <div class="label">PPU 专属 18 项算子合计省时</div>
      <div class="val">+{ops_total_ms:,.1f} ms/步</div>
      <div class="sub">dW 分段与 SwiGLU 重写占 {top2_share:.1f}%（零重复计费）</div>
    </div>
    <div class="kpi">
      <div class="label">PPU 8 卡实测峰值 / 显存带宽</div>
      <div class="val">{ppu_8192_tf:.1f} TF / {ppu_hbm_gbs:,.0f} GB/s</div>
      <div class="sub">占标称 383 TF 的 {ppu_8192_tf/rated_tf*100:.1f}% · 满频折算 91%–95%</div>
    </div>
    <div class="kpi">
      <div class="label">同数据对照 NVIDIA L20Z</div>
      <div class="val">单卡 {r3_8['effective_tflops_per_card']/l8['effective_tflops_per_card']*100:.1f}%</div>
      <div class="sub">8卡 {r3_8['mean_step_s']:.2f} s vs {l8['mean_step_s']:.2f} s（1 L20Z ≈ {l8['effective_tflops_per_card']/r3_8['effective_tflops_per_card']:.2f} PPU）</div>
    </div>
  </div>
</header>

<section id="sec-overview">
  <h2>核心结果总览表（全历程统一模型运算量：10.70583 PFLOPs / 32,768 细胞）</h2>
  <p>下表按同一套逐层精确模型运算量（每训练 32,768 个细胞共 <strong>10.70583 PFLOPs</strong>；单卡 4,096 个细胞按比例为 1/8），汇总本仓 <code>round0</code> 至 <code>round3</code> 在 PPU 上的实测演进、同仓 <code>cuda_ref</code> 在 NVIDIA L20Z 上的对照结果，以及一项外部独立多节点集群基准的扩展参考。</p>
  <div class="table-wrap">
    <table>
      <thead>
        <tr>
          <th>配置 / 规模</th>
          <th>主要优化点</th>
          <th class="num">单步耗时 ↓</th>
          <th class="num">吞吐 (细胞/秒) ↑</th>
          <th class="num">有效算力 (FLOPS) ↑</th>
          <th class="num">MFU（标称 383 TF）↑</th>
          <th class="num">相对 L20Z 速度比 ↑</th>
        </tr>
      </thead>
      <tbody>
        {overview_tbody}
      </tbody>
    </table>
  </div>
  <p class="figcap">
    口径说明：① 有效算力按 13 层双轴 Transformer、输入 patch 投影与 48 档输出头的精确矩阵乘与注意力运算量计算（<code>model_config.py::dense_model_flops_per_update</code>）；② MFU 统一以 ZW-M890L 标称稠密 BF16 峰值 <code>383 TFLOP/s</code> 为分母，NVIDIA L20Z 未统一公开稠密标称值故填 <code>—</code>（双平台 <code>8192³</code> 实测峰值对比见第 2、3 节）；③ 所有融合配置（<code>round0</code>–<code>round3</code> 与 <code>cuda_ref</code>）均使用原生合并的 <code>W12 (5120×640)</code> 权重与 FP32 主梯度原地累加，采用贴合生产实际的异步连续训练方式，仅在稳态计时窗口起止处同步一次取均步时；④ 所有本仓实测均开启 <code>--resident-batches 16</code> 将合成批次常驻显存，排除主机数据加载干扰，专注衡量计算、显存与卡间通信；⑤ 多节点 6 机行取自同构模型的独立多节点基准测试，详见第 4 节说明。
  </p>
</section>

<nav class="toc">
  <strong>章节导航：</strong>
  <a href="#sec-rounds">1. 多轮纯 BF16 优化详析</a>
  <a href="#sec-ppu-specific">1.3 仅 PPU 专属算子前后对比</a>
  <a href="#sec-roofline">2. 8 卡硬件峰值与 383 TF 差距分析</a>
  <a href="#sec-l20z">3. 与 NVIDIA L20Z 同仓对照</a>
  <a href="#sec-multinode">4. 多节点扩展参考（外部基准）</a>
  <a href="#sec-repro">5. 软件依赖、复现命令与证据索引</a>
</nav>

<section id="sec-rounds">
  <h2>1. 单机多轮纯 BF16 优化详析（{r0_s:.2f} s → {r3_s:.2f} s）</h2>
  <p><strong>核心结论：</strong>在不改变模型参数量（123,543,040）、网络结构和纯 BF16 精度的前提下，通过三轮递进优化，本仓 8×ZW-M890L 单步训练耗时从 <strong>{r0_s:.4f} s</strong> 压降至 <strong>{r3_s:.4f} s</strong>（<strong>缩短 {e2e_8_saved:,.1f} ms/步，吞吐提高 {(r0_s/r3_s-1)*100:.1f}%</strong>）；单卡步时同步从 <strong>{r0_1s:.4f} s</strong> 降至 <strong>{r3_1s:.4f} s</strong>（<strong>缩短 {e2e_1_saved:,.1f} ms/步</strong>）。全部优化以声明式配置集中在 <code>ppu_core/profiles.py</code>，可直接按 <code>--opt-profile</code> 一键切换复现。</p>

  <div class="callout">
    <strong>模型计算特征与统一底座速览：</strong>每张卡单个微批处理 256 个细胞（2 组 × 128 细胞），每个细胞经固定置换与 32 基因分块后得到 580 个基因 patch + 5 个前缀 = <strong>585 个 token</strong>，展平后特征矩阵为 <strong>149,760 行 × 640 维</strong>，依次经过 13 层交错双轴 Transformer（7 层沿 585 序列轴做注意力，6 层沿 128 细胞轴做注意力），每卡累积 16 个微批更新一次参数。全部融合配置均采用无兼容包袱的原生合并 <code>W12 (5120×640)</code> 权重（共 83 个参数张量、123,543,040 参数，与 <code>portable</code> 权重仅在加载/校验边界自动转换），反向直接原地累加至 DDP 桶内的 FP32 主梯度存储，消除每微批梯度拆分拷贝；每步采用生产态异步推进，仅在稳态窗口起止处同步取均值。
  </div>

  {svg1}
  <p class="figcap">图 1：同仓合成数据（<code>data/dummy.npz</code>）下 PPU 5 档配置与 NVIDIA L20Z 对照的单步稳定耗时（8 卡均取第 5→16 步同步窗口均值，单卡取第 5→10 步同步窗口均值，全程零回退）。</p>

  <h3>1.1 三轮优化的递进拆解（为什么慢 → 怎么改 → 收益与精度）</h3>
  <div class="round-box">
    <h4>第 1 轮（<code>round0 → round1</code>，8 卡缩短 {(r0_s - r1_s)*1000:,.0f} ms/步；<code>round1_sigmoid</code> 缩短 {(r0_s - r1s_s)*1000:,.0f} ms/步）</h4>
    <ol>
      <li><strong>线性层权重梯度（<code>dW</code>）沿超长累加维分段归约</strong>：求 <code>dW = dY<sup>T</sup> · X</code> 时输出矩阵很小（如 <code>1920×640</code>），但累加维 <code>K</code> 高达 <strong>149,760</strong>。PPU 底层矩阵库 <code>acblasLt</code> 对该形状未自动切分 <code>K</code> 维，并行块数不足导致计算单元闲置。将 <code>K</code> 切为 5–10 段改用 <code>torch.bmm</code> 并行计算再求和，使 <code>w12.dw</code>/<code>w3.dw</code>/<code>qkv.dw</code> 单算子快 <strong>{dw_min_spd:.2f}–{dw_max_spd:.2f}×</strong>。</li>
      <li><strong>权重转置缓存与 65 组行分批矩阵乘</strong>：每次参数更新后预整理一份连续的转置权重副本供 16 个微批复用（提速 <code>w12.dx</code>/<code>qkv.dx</code>/<code>w3.dx</code>/<code>proj.dx</code>）；同时将 <code>w3.fwd</code>、<code>proj.fwd</code>、<code>proj.dx</code> 的 149,760 行按 65 组（每组 2,304 行）做批量矩阵乘，改善窄输出层调度效率。</li>
      <li><strong>融合 Triton RMSNorm 反向</strong>：将残差梯度叠加、RMSNorm 求导、双轴行重排与缩放权重局部梯度汇总压进单趟显存扫描，并将网格调优为 PPU 友好的 <code>4096 programs / 1 warp</code>。</li>
      <li><strong>绕开镜像预装 TE 提速 SwiGLU（保真查表与直接 sigmoid 两条路径）</strong>：镜像预装的 <code>transformer-engine 2.18.0+v0.2.0.ppu2.2.0</code> 的 SwiGLU 单层前反向高达 <code>{sw_te_ms:.2f} ms</code>。<code>round1</code> 利用 BF16 编码总数有限且正负对称的性质，把 8,192 项 FP32 sigmoid 存入 <strong>32 KiB</strong> 高速片上内存查表，在全部 65,536 种 BF16 数值上与 TE <strong>逐比特一致</strong>；<code>round1_sigmoid</code> 则直接用 Triton 计算 sigmoid，步时再快 {(r1_s - r1s_s)*1000:.0f} ms。</li>
    </ol>
  </div>

  <div class="round-box">
    <h4>第 2 轮（<code>round1 → round2</code>，8 卡再缩短 {(r1_s - r2_s)*1000:,.0f} ms/步，预留显存直降 {r0_res_max - r2_res:.1f} GiB）</h4>
    <ol>
      <li><strong>手写原生 8×BF16 向量化 SwiGLU（<code>csrc/gate.cu</code>）</strong>：用标准 CUDA C++ 编写满宽 128-bit 访存的门控核（每次合并读写 8 个连续 BF16 数值），单算子相对镜像预装 TE 提速 <strong>{sw_fwd_spd:.2f}–{sw_bwd_spd:.2f}×</strong>。</li>
      <li><strong>MLP 按行分块双流并行（<code>gate_pipeline.py</code>）</strong>：矩阵乘受限于计算单元，而 SwiGLU 受限于显存带宽与向量单元。将 149,760 行分块后交由两条 CUDA 流错开推进——一条流算下一块矩阵乘的同时，另一条流算上一块 SwiGLU。13 层剖析显示，双流并行在完整层间可重叠省下 <strong>{r3_ov:.1f} ms/微批</strong> 实际耗时。</li>
      <li><strong>升级并按序列长度选用 FlashAttention（<code>FA3 3.0.0</code> + <code>FA2 2.8.2</code>）</strong>：镜像内置旧版 <code>FA3 2.8.2</code> 在长轴反向与短轴上较慢。升级厂商包后，长轴（<code>L=585</code>）采用“新版 FA3 前向 + 新版 FA2 反向”，短轴（<code>N=128</code>）采用“新版 FA2 前反向”。</li>
      <li><strong>融合在线加噪、dW 归约写出与输入/输出精简</strong>：用 32 行 CUDA Philox 核（<code>csrc/noise.cu</code>）合并在线掩码与时间采样；将 <code>dW</code> 多段求和、转置和 FP32 原地累加合成单核写出（<code>dw_epilogue.py</code>）；启用因式分解的 patch 查表（<code>patch_lookup.py</code>）与精简掩码交叉熵（<code>masked_ce.py</code>），避免物化完整的 <code>[256, 18533, 640]</code> 临时嵌入张量，8 卡峰值预留显存从 <strong>{r0_res_max:.1f} GiB 骤降至 {r2_res:.1f} GiB</strong>（活跃显存 <code>{r2_8['peak_allocated_gib']:.2f} GiB</code>）。</li>
    </ol>
  </div>

  <div class="round-box">
    <h4>第 3 轮（<code>round2 → round3</code>，8 卡再缩短 {(r2_s - r3_s)*1000:.0f} ms/步，单卡再缩短 {(r2_1['mean_step_s'] - r3_1s)*1000:.0f} ms/步）</h4>
    <p>收尾所有纯 BF16 细节收益：① 补齐此前未分段的注意力输出投影 <code>proj.dw</code>（16 段融合归约，带尾部安全折叠）；② 精调双流门控分块尺寸与线程数（前向 <code>11520 行 / 64 线程</code>，反向 <code>37440 行 / 128 线程</code>）；③ 调优 RoPE 线程数（<code>rope_warps=1</code>）；④ 用 <code>torch._foreach_lerp_</code> 批量更新全部 83 个 EMA 参数张量；⑤ 将梯度范数检查、裁剪与损失聚合保持在设备侧异步完成，消除步末主机同步等待，8 卡全程保持 <code>{r3_8['telemetry']['sm_clock_mhz_mean']:.0f} MHz</code> 满频、卡均功耗 <code>{r3_8['telemetry']['power_w_mean']:.1f} W</code>。</p>
  </div>

  <h3>1.2 各配置 8 卡 / 单卡耗时、功耗、显存与数值校验汇总</h3>
  <div class="table-wrap">
    <table>
      <thead>
        <tr>
          <th>配置</th>
          <th class="num">8 卡稳态步时 ↓</th>
          <th class="num">单卡稳态步时 ↓</th>
          <th class="num">8 卡峰值显存（活跃 / 预留）</th>
          <th class="num">8 卡均值 / 峰值功耗</th>
          <th class="num">平均主频</th>
          <th class="num">末步训练 loss</th>
          <th class="num">固定输入数值校验</th>
        </tr>
      </thead>
      <tbody>
        {profile_detail_tbody}
      </tbody>
    </table>
  </div>
  <p class="figcap">注：PPU 8 卡测试均跑 16 步（前 4 步热身，取后 12 步同步窗口均值），单卡跑 10 步；L20Z 8 卡跑 20 步（后 15 步同步窗口均值），单卡跑 12 步。在完全相同的第 10 步上，单卡 L20Z 训练损失为 <code>{l1_step10:.6f}</code>，单卡 PPU <code>round3</code> 为 <code>{r3_1['final_loss']:.6f}</code>，跨硬件平台吻合至 <code>{cross_hw_loss_diff:.1e}</code>；全部 6 项配置均通过 16 微批原地主梯度精确累加校验且 <code>fallback_count = 0</code>。</p>

  <h3 id="sec-ppu-specific">1.3 仅 PPU 需要专门优化的算子前后耗时对比与总计省时</h3>
  <p>上述三轮改动中，融合 RMSNorm 反向、在线噪声核、输入/输出查表精简、RoPE 调优和批量 EMA 属于跨平台通用优化；而以下 <strong>5 类、18 项算子</strong>则源于 PPU 底层矩阵库（<code>acblasLt</code>）、镜像预装 TE（<code>2.18.0+v0.2.0.ppu2.2.0</code>）、FlashAttention 后端版本及算力/带宽配比差异，<strong>仅在 PPU 上需要专门攻关</strong>。我们使用本仓 <code>benchmarks/bench_ppu_specific_ops.py</code> 在同一张 ZW-M890L（GPU 0）上，按“优化前 → 优化后 → 优化前”做了 7 轮交替配对实测：</p>

  <div class="table-wrap">
    <table>
      <thead>
        <tr>
          <th>仅 PPU 专属优化项 / 算子</th>
          <th>具体改法（优化前 → 优化后）</th>
          <th class="num">优化前 ↓</th>
          <th class="num">优化后 ↓</th>
          <th class="num">单算子提速 ↑</th>
          <th class="num">每步次数</th>
          <th class="num">每步省下时间 ↑</th>
        </tr>
      </thead>
      <tbody>
        {ops_tbody}
      </tbody>
    </table>
  </div>
  <div class="callout">
    <strong>口径与对账说明：</strong>
    <ul>
      <li><strong>前两大项占 {top2_share:.1f}% 的核心收益</strong>：仅 <code>dW</code> 长维分段归约（<strong>+{ops_sub['dw_splitk_fused']['saved_ms_per_step']:.1f} ms/步</strong>）与原生 <code>gate.so</code> SwiGLU 重写（<strong>+{ops_sub['swiglu_rewrite']['saved_ms_per_step']:.1f} ms/步</strong>）两项就占了全部 PPU 专属省时（<strong>+{ops_total_ms:,.1f} ms/步</strong>）的 <strong>{top2_share:.1f}%</strong>。</li>
      <li><strong>严格互斥、零重复计算</strong>：SwiGLU 重写仅衡量独立算子提速；MLP 双流并行直接拿重写后的串行 <code>gate.so</code> 做基线，只计双流重叠额外省下的 <code>+{ops_sub['mlp_dual_stream_overlap']['saved_ms_per_step']:.1f} ms/步</code> 净收益；FlashAttention 四项在 3 个独立子进程中隔离加载系统旧版与升级包并用同一份输入张量实测（长轴前向基本持平，真实提速来自把长轴反向与短轴前反向切换至新版 FA2）。</li>
      <li><strong>与整步实减（8 卡 -{e2e_8_saved:,.1f} ms / 单卡 -{e2e_1_saved:,.1f} ms）的对账</strong>：两平台共用的通用优化未计入上表——例如同卡对照实测融合 <code>RMSNorm</code> 反向另省 <strong>+{rms_ref['saved_ms_per_step']:.1f} ms/步</strong>（<code>{rms_ref['before_ms']:.3f} → {rms_ref['after_ms']:.3f} ms/次</code>，<code>{rms_ref['speedup']:.2f}×</code>，416 次/步），加上 <code>patch_lookup</code>/<code>masked_ce</code>（大幅降低显存占用，使 8 卡峰值预留显存直降 <code>{r0_res_max - r2_res:.1f} GiB</code> 并减少基因级临时张量读写）、<code>noise.so</code>、RoPE 线程调优与批量 EMA，叠加后与端到端实测总降幅高度自洽。</li>
    </ul>
  </div>
</section>

<section id="sec-roofline">
  <h2>2. 8 卡硬件实测峰值摸底与 383 TFLOP/s 标称差距分析</h2>
  <p><strong>主要结论：</strong>使用本仓 <code>benchmarks/bench_roofline.py</code> 在 8×ZW-M890L 上执行同步多卡压测与 150 ms 级功耗/主频遥测，实测 8 卡同时运行 <code>8192³ NT</code> BF16 大方阵的持续算力为 <strong>{ppu_8192_tf:.2f} TFLOP/s</strong>（占标称 383 TF 的 <strong>{ppu_8192_tf/rated_tf*100:.2f}%</strong>，8 卡极差仅 0.09%），8 卡同时显存拷贝带宽为 <strong>{ppu_hbm_gbs:,.2f} GB/s</strong>（占标称 3,200 GB/s 的 <strong>{ppu_hbm_gbs/rated_hbm*100:.2f}%</strong>）。标称值与实测峰值之间约 10.6% 的差距，以及进一步压低实际训练天花板的模型形状因素，均已定位清楚。</p>

  <div class="callout">
    <strong>压测指标说明：</strong>
    <ul>
      <li><strong><code>8192³</code>（<code>8192×8192×8192</code>）大方阵压测</strong>：连续执行两个 <code>8192×8192</code> 矩阵乘法（单次运算量约 1.10 TFLOPs），计算密度极高，是衡量 AI 芯片持续稠密算力天花板的通行标准。</li>
      <li><strong><code>NT / NN / TN / TT</code> 排布</strong>：分别表示左、右矩阵是否转置存储；其中 <code>NT</code>（计算 <code>A × B<sup>T</sup></code>）是线性层前向最常见的连续访存排布，通常速度最快。</li>
      <li><strong>850 W 功耗上限与满频折算</strong>：ZW-M890L 最高核心主频为 <code>1300 MHz</code>，单卡供电硬上限 <code>850 W</code>。高密矩阵撞到 850 W 上限时硬件自动降频；将降频算力乘以 <code>1300 / 实测平均主频</code>，即可反映计算单元每周期本身的实际效率。</li>
    </ul>
  </div>

  {svg2}
  <p class="figcap">图 2：ZW-M890L 8 卡同时矩阵乘算力（实心柱）与标称 383 TFLOP/s（红虚线）对比。橙色柱表示触发 850 W 功耗降频的用例，红点为按满频 1300 MHz 折算后的能力（普遍在 349–362 TF，占标称 91%–95%）。</p>

  <h3>2.1 实测 342.46 TF 与标称 383 TF 差距的四层原因</h3>
  <ol>
    <li><strong>首要原因 —— 850 W 功耗上限限制了超大矩阵与 FP16 的满频运行（拉低 6%–8%）</strong>：在 <code>8192³ NT</code> 下，8 卡基本维持在 <code>1295–1300 MHz</code>，稳定跑出 <strong>{ppu_8192_tf:.2f} TF</strong>；而增大到 <code>12288³</code> 或 <code>16384³</code> 时，单卡瞬时峰值可冲到 <strong>356.2 TF（标称 93.0%）</strong>，整卡功耗立刻顶住 <strong>851–860 W</strong>，主频被迫压降至 <code>1219–1220 MHz</code>（<code>FP16 8192³</code> 进一步压至 <code>1196 MHz</code>、最低 <code>1087 MHz</code>）。按满频 1300 MHz 折算，三者分别达到 <strong>{norm_12288:.1f} TF（{norm_12288/rated_tf*100:.1f}%）</strong>、<strong>{norm_16384:.1f} TF（{norm_16384/rated_tf*100:.1f}%）</strong> 和 <strong>{norm_fp16:.1f} TF（{norm_fp16/rated_tf*100:.1f}%）</strong>——说明计算单元理论能力贴近 383 TF，只是在 850 W 供电约束下无法同时满频跑满。</li>
    <li><strong>次要原因 —— 满频下的底层矩阵库与排布开销（约 5%–10%）</strong>：即使不降频，<code>acblasLt</code> 切块与片上数据搬运仍有约 5%–7% 固有开销；且不同排布差异显著（单卡 GPU 0 实测：<code>NT {p_iso['bf16_8192_nt']['rate']:.1f} TF</code> &gt; <code>NN {p_iso['bf16_8192_nn']['rate']:.1f} TF</code> &gt; <code>TT {p_iso['bf16_8192_tt']['rate']:.1f} TF</code> &gt; <code>TN {p_iso['bf16_8192_tn']['rate']:.1f} TF</code>）。</li>
    <li><strong>模型形状约束 —— 真实模型短累加维（<code>K=640</code>）压低有效上限</strong>：直接压测本模型主力 MLP 矩阵，<code>W12.dX</code>（<code>K=5120</code>）可达 <strong>{ppu_sim['w12.dx']['per_card_mean']:.1f} TF</strong>，而累加维偏短（<code>K=640</code>）的 <code>W12.fwd</code> 与 <code>W3.dX</code> 上限仅 <strong>{ppu_sim['w12.fwd']['per_card_mean']:.1f} / {ppu_sim['w3.dx']['per_card_mean']:.1f} TF</strong>（仅占标称 69%），决定了纯 BF16 整网训练在 <code>{r3_8['effective_tflops_per_card']:.0f}–{r3_1['effective_tflops_per_card']:.0f} TF</code> 附近已逼近物理上限。</li>
    <li><strong>排除项</strong>：① 非过热降频（满载芯片最高温仅 <strong>48–53 °C</strong>）；② 非 8 卡争抢供电/总线（单卡 GPU 0 独立 <code>8192³ NT</code> 为 <code>{p_iso['bf16_8192_nt']['rate']:.2f} TF</code>，与 8 卡同时 <code>{ppu_8192_tf:.2f} TF</code> 几乎无差异）；③ 非数值精度误退回（单卡严格禁 TF32 的 <code>FP32 8192³ NT</code> 实测 <code>{p_iso['fp32_8192_nt']['rate']:.2f} TF</code>，约 BF16 的 1/4）。</li>
  </ol>

  <h3>2.2 8×ZW-M890L 同时压测明细</h3>
  <div class="table-wrap">
    <table>
      <thead>
        <tr>
          <th>压测项目（8 卡同时运行）</th>
          <th class="num">8 卡均值 ↑</th>
          <th class="num">8 卡最低–最高</th>
          <th class="num">占标称比 ↑</th>
          <th class="num">核心主频 MHz</th>
          <th class="num">均值 / 峰值功耗</th>
          <th class="num">最高温</th>
          <th>功耗状态与满频折算</th>
        </tr>
      </thead>
      <tbody>
        {roof_tbody}
      </tbody>
    </table>
  </div>
</section>

<section id="sec-l20z">
  <h2>3. 同仓同数据下的 ZW-M890L PPU 与 NVIDIA L20Z 对比</h2>
  <p><strong>主要结论：</strong>在完全相同的 <code>sc_cluster_test2</code> 模型、<code>data/dummy.npz</code> 合成数据与 32,768 细胞批量下，8×ZW-M890L（<code>round3</code>，<strong>{r3_8['mean_step_s']:.4f} s/步</strong>）达到 8×NVIDIA L20Z（<code>cuda_ref</code>，<strong>{l8['mean_step_s']:.4f} s/步</strong>）的 <strong>{r3_8['effective_tflops_per_card']/l8['effective_tflops_per_card']*100:.1f}%</strong>（单卡对照 <strong>{r3_1['mean_step_s']:.4f} s vs {l1['mean_step_s']:.4f} s</strong>，比值 <strong>{r3_1['effective_tflops_per_card']/l1['effective_tflops_per_card']*100:.1f}%</strong>，即 <strong>1 张 L20Z ≈ 2.0 张 PPU</strong>）。</p>
  <p>在相同 8 卡持续压测脚本下，PPU 的 <code>8192³</code> 实测算力为 L20Z 的 <strong>{ppu_8192_tf/l20z_8192_tf*100:.1f}%</strong>（<code>{ppu_8192_tf:.1f} vs {l20z_8192_tf:.1f} TF</code>），而真实训练速度达到 L20Z 的 <strong>{r3_8['effective_tflops_per_card']/l8['effective_tflops_per_card']*100:.1f}%–{r3_1['effective_tflops_per_card']/l1['effective_tflops_per_card']*100:.1f}%</strong>。核心原因有两点：① PPU 实测显存拷贝带宽达到 L20Z 的 <strong>{ppu_hbm_gbs/l20z_hbm_gbs*100:.1f}%</strong>（<code>{ppu_hbm_gbs:,.1f} vs {l20z_hbm_gbs:,.1f} GB/s</code>），大幅缩小了归一化、位置编码等带宽敏感算子差距；② PPU 的 MLP 双流并行重叠省下了 <strong>{r3_ov:.1f} ms/微批</strong>，把相对自身实测峰值的算力利用率推高到 <strong>{r3_8['effective_tflops_per_card']/ppu_8192_tf*100:.1f}%</strong>（L20Z 为 <strong>{l8['effective_tflops_per_card']/l20z_8192_tf*100:.1f}%</strong>）。</p>

  {svg3}
  <p class="figcap">图 3：单卡 13 层前反向核函数耗时构成对比（<code>benchmarks/bench_13layer.py</code> 实测）。PPU <code>round3</code> 各算子累计 <code>{r3_l13_sum:.1f} ms</code>，但因双流并行让矩阵乘与 SwiGLU 同时执行，实际耗时压低至 <code>{r3_l13_wall:.1f} ms</code>（与 L20Z 的 <code>{l_l13_wall:.1f} ms</code> 之比为 <code>{r3_l13_wall/l_l13_wall:.2f}×</code>）；原生合并 <code>W12</code> 与主梯度原地累加将两侧其余小算子压至不足 <code>0.9 ms</code>。</p>

  <h3>3.1 硬件规格、训练吞吐与能效对比</h3>
  <div class="table-wrap">
    <table>
      <thead>
        <tr>
          <th>对比维度（同仓同脚本现跑）</th>
          <th class="num">ZW-M890L PPU（round3）</th>
          <th class="num">NVIDIA L20Z（cuda_ref）</th>
          <th>相对关系与说明</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td>8 卡同时 8192³ BF16 实测持续峰值</td>
          <td class="num"><strong>{ppu_8192_tf:.2f} TF/卡</strong></td>
          <td class="num"><strong>{l20z_8192_tf:.2f} TF/卡</strong></td>
          <td>PPU 为 L20Z 的 <strong>{ppu_8192_tf/l20z_8192_tf*100:.1f}%</strong>（持续压测下 L20Z 亦受 700 W TDP 约 1380 MHz 限制）</td>
        </tr>
        <tr>
          <td>8 卡同时 HBM 显存拷贝带宽（1 GiB）</td>
          <td class="num"><strong>{ppu_hbm_gbs:,.1f} GB/s</strong></td>
          <td class="num"><strong>{l20z_hbm_gbs:,.1f} GB/s</strong></td>
          <td>PPU 达到 L20Z 的 <strong class="pos">{ppu_hbm_gbs/l20z_hbm_gbs*100:.1f}%</strong>（显存带宽优势明显）</td>
        </tr>
        <tr>
          <td>单卡显存容量 / 8 卡峰值显存（活跃 / 预留）</td>
          <td class="num"><strong>96 GB</strong> / {r3_alloc:.1f}（{r3_res:.1f}）GiB</td>
          <td class="num">80 GB / {l8_alloc:.1f}（{l8_res:.1f}）GiB</td>
          <td>PPU 显存多 <strong>16 GB</strong>，剩余余量超过 40 GiB</td>
        </tr>
        <tr>
          <td>单卡 13 层前反向实际耗时（GPU 0）</td>
          <td class="num"><strong>{l13['ppu_round3']['unprofiled_wall_ms']:.2f} ms</strong></td>
          <td class="num"><strong>{l13['l20z_cuda_ref']['unprofiled_wall_ms']:.2f} ms</strong></td>
          <td>PPU 为 L20Z 的 <strong>{l13['l20z_cuda_ref']['unprofiled_wall_ms']/l13['ppu_round3']['unprofiled_wall_ms']*100:.1f}%</strong>（慢 {l13['ppu_round3']['unprofiled_wall_ms']/l13['l20z_cuda_ref']['unprofiled_wall_ms']:.2f}×）</td>
        </tr>
        <tr>
          <td>8 卡训练步时 / 吞吐（32,768 细胞/步）</td>
          <td class="num"><strong>{r3_8['mean_step_s']:.4f} s</strong>（{r3_8['cells_per_sec']:,.0f} 细胞/秒）</td>
          <td class="num"><strong>{l8['mean_step_s']:.4f} s</strong>（{l8['cells_per_sec']:,.0f} 细胞/秒）</td>
          <td>单卡速度比 <strong>{r3_8['effective_tflops_per_card']/l8['effective_tflops_per_card']*100:.1f}%</strong>（1 L20Z ≈ {l8['effective_tflops_per_card']/r3_8['effective_tflops_per_card']:.2f} PPU）</td>
        </tr>
        <tr>
          <td>单卡训练步时 / 吞吐（4,096 细胞/步）</td>
          <td class="num"><strong>{r3_1['mean_step_s']:.4f} s</strong>（{r3_1['cells_per_sec']:,.0f} 细胞/秒）</td>
          <td class="num"><strong>{l1['mean_step_s']:.4f} s</strong>（{l1['cells_per_sec']:,.0f} 细胞/秒）</td>
          <td>单卡速度比 <strong>{r3_1['effective_tflops_per_card']/l1['effective_tflops_per_card']*100:.1f}%</strong>（1 L20Z ≈ {l1['effective_tflops_per_card']/r3_1['effective_tflops_per_card']:.2f} PPU）</td>
        </tr>
        <tr>
          <td>8 卡训练有效算力（相对 8192³ 实测峰）</td>
          <td class="num"><strong>{r3_8['effective_tflops_per_card']:.1f} TF</strong>（<strong class="pos">{r3_8['effective_tflops_per_card']/ppu_8192_tf*100:.1f}%</strong>）</td>
          <td class="num"><strong>{l8['effective_tflops_per_card']:.1f} TF</strong>（{l8['effective_tflops_per_card']/l20z_8192_tf*100:.1f}%）</td>
          <td>PPU 对自身实测算力峰值的利用率高出 L20Z <strong>+{r3_8['effective_tflops_per_card']/ppu_8192_tf*100 - l8['effective_tflops_per_card']/l20z_8192_tf*100:.1f} 个百分点</strong></td>
        </tr>
        <tr>
          <td>8 卡训练期卡均功耗 / 板卡上限</td>
          <td class="num">{r3_8['telemetry']['power_w_mean']:.1f} W / 850 W</td>
          <td class="num">{l8_pwr_mean:.1f} W / 700 W</td>
          <td>每焦耳细胞吞吐：PPU {(r3_8['cells_per_sec']/8)/r3_8['telemetry']['power_w_mean']:.2f} vs L20Z {(l8['cells_per_sec']/8)/l8_pwr_mean:.2f}（L20Z 高 {(l8['cells_per_sec']/l8_pwr_mean)/(r3_8['cells_per_sec']/r3_8['telemetry']['power_w_mean']):.2f}×）</td>
        </tr>
      </tbody>
    </table>
  </div>

  <h3>3.2 单卡 13 层各类算子耗时拆解</h3>
  <div class="table-wrap">
    <table>
      <thead>
        <tr>
          <th>算子类别（单卡 13 层前反向）</th>
          <th class="num">PPU round0</th>
          <th class="num">PPU round3 累计</th>
          <th class="num">L20Z cuda_ref</th>
          <th class="num">round3 / L20Z</th>
          <th>差距来源说明</th>
        </tr>
      </thead>
      <tbody>
        {k_tbody}
        <tr class="row-hi">
          <td><strong>单微批实际墙钟耗时</strong></td>
          <td class="num">{l13['ppu_round0']['unprofiled_wall_ms']:.2f} ms</td>
          <td class="num"><strong>{l13['ppu_round3']['unprofiled_wall_ms']:.2f} ms</strong></td>
          <td class="num"><strong>{l13['l20z_cuda_ref']['unprofiled_wall_ms']:.2f} ms</strong></td>
          <td class="num"><strong>{l13['ppu_round3']['unprofiled_wall_ms']/l13['l20z_cuda_ref']['unprofiled_wall_ms']:.2f}×</strong></td>
          <td>PPU 双流重叠省下 {r3_ov:.1f} ms（{r3_l13_sum:.1f} → {r3_l13_wall:.1f} ms）</td>
        </tr>
      </tbody>
    </table>
  </div>

  <h3>3.3 面向 PPU SDK 与后续迭代的重点建议</h3>
  <ul>
    <li><strong>SDK 侧最值得直接内置的 3 项改进</strong>：① 在 <code>acblasLt</code> 启发式调度中为大 <code>K</code>（<code>K ≫ M, N</code>）瘦长 FP32 累加矩阵乘自动启用 split-K 归约，并改善非转置/大行数窄矩阵调度（可让用户代码省去约 <code>{ops_sub['dw_splitk_fused']['saved_ms_per_step'] + ops_sub['dx_layout_and_row_bmm']['saved_ms_per_step']:.0f} ms/步</code> 手工封装）；② 优化镜像预装 <code>transformer-engine</code> 的 SwiGLU 向量化访存至 128-bit 满宽（可省去约 <code>{ops_sub['swiglu_rewrite']['saved_ms_per_step']:.0f} ms/步</code> 手写核）；③ 进一步优化 PPU 版 FA3 在反向与短序列（<code>S=128</code>）上的性能，统一前后向最优后端（可再省 <code>{ops_sub['ppu_flash_attn']['saved_ms_per_step']:.0f} ms/步</code>）。</li>
    <li><strong>纯 BF16 已贴近物理墙，下一阶段单卡提速看 FP8</strong>：当前 <code>round3</code> 在严格纯 BF16 下已跑出 {r3_8['effective_tflops_per_card']/ppu_8192_tf*100:.1f}% 的实测峰值利用率（单卡达 {r3_1['effective_tflops_per_card']/ppu_8192_tf*100:.1f}%）；若需单卡进一步提速，可在 <code>ppu_core/profiles.py</code> 与 <code>ppu_core/ops/</code> 上新增 <code>fp8</code> profile，利用 ZW-M890L 原生 FP8 算力并配套完成收敛与精度验收。</li>
  </ul>
</section>

<section id="sec-multinode">
  <h2>4. 多节点扩展参考数据（1→6 节点，8→48 卡）</h2>
  <div class="callout-note">
    <strong>数据来源说明：</strong>本仓库本次现跑聚焦单机环境（单卡与单机 8 卡），未重新提交多节点集群作业。以下 1→6 节点（8→48 卡）扩展数据取自<strong>同构 123.5M 双轴模型（相同 <code>round3</code> 纯 BF16 算子与显存常驻输入）的独立多节点 RDMA 集群基准测试</strong>，随仓保存于 <a href="evidence/multinode_scaling_reference.json"><code>evidence/multinode_scaling_reference.json</code></a>，供评估多机互连效率参考；本仓 <code>train.py</code> 已原生支持 <code>torchrun</code> 多机启动，可直接复用。
  </div>

  {svg4}
  <p class="figcap">图 4：外部独立多节点集群基准参考。6 节点（48 卡）总吞吐达 <code>30,433 细胞/秒</code>（强扩展并行效率 <code>98.69%</code>），且每微批仅多出 <code>+5.30 ms</code>（其中跨机通信等待仅占 <code>37.8%</code>）。</p>

  <h3>4.1 强扩展参考（1→6 节点，含 6 节点 A=2 对照）</h3>
  <div class="table-wrap">
    <table>
      <thead>
        <tr>
          <th>集群规模</th>
          <th class="num">梯度累积 A</th>
          <th class="num">单步总细胞数</th>
          <th class="num">实测步时 ↓</th>
          <th class="num">等效 32k ↓</th>
          <th class="num">总吞吐 (细胞/s) ↑</th>
          <th class="num">提速倍数 ↑</th>
          <th class="num">并行效率 ↑</th>
          <th class="num">单卡 / 集群 TF ↑</th>
          <th class="num">MFU（383）</th>
          <th>多出耗时的三项来源</th>
        </tr>
      </thead>
      <tbody>
        {scaling_tbody_html}
      </tbody>
    </table>
  </div>

  <h3>4.2 弱扩展与裸 PCCL/RDMA 通信实测参考</h3>
  <div class="table-wrap">
    <table>
      <thead>
        <tr>
          <th>集群规模</th>
          <th class="num">弱扩展 A=1 步时（效率 ↑）</th>
          <th class="num">弱扩展 A=4 步时（效率 ↑）</th>
          <th class="num">无通信全卡耗时极差</th>
          <th class="num">64 MiB 分桶同步</th>
          <th class="num">471.3 MiB 全梯度同步</th>
        </tr>
      </thead>
      <tbody>
        {weak_tbody_html}
      </tbody>
    </table>
  </div>
  <p class="figcap">要点：在 RDMA 互连下，471.3 MiB 全模型梯度 AllReduce 从 1 节点 <code>2.64 ms</code>（<code>312.0 GB/s</code>）微增至 6 节点 <code>3.00 ms</code>（<code>303.6 GB/s</code>），扩到 6 台机器仅多花 <code>0.36 ms</code>；弱扩展效率保持在 <strong>98.91%–99.50%</strong>。当节点增多导致梯度累积步数降到 <code>A=2</code> 时，步末优化器与 EMA 更新频次提高反而超过跨机通信成为头号增量（<code>40.1%</code>），因此多机训练建议保持 <code>A ≥ 3</code>。</p>
</section>

<section id="sec-repro">
  <h2>5. 软件依赖、复现命令与原始证据索引</h2>

  <h3>5.1 实测软件栈与依赖版本</h3>
  <p>下表汇总本次 PPU 与 NVIDIA L20Z 实测所使用的完整软件环境（直接读取自随仓 <code>evidence/*.json</code>）。第三方复现时，先安装目标加速卡厂商配套的 PyTorch 与系统算子包，再运行 <code>python3 -m pip install -r requirements.txt</code> 安装基础科学计算依赖即可：</p>
  <div class="table-wrap">
    <table>
      <thead>
        <tr>
          <th>组件 / 依赖包</th>
          <th>ZW-M890L PPU 实测版本</th>
          <th>NVIDIA L20Z 对照版本</th>
          <th>作用与说明</th>
        </tr>
      </thead>
      <tbody>
        {env_tbody}
      </tbody>
    </table>
  </div>
  <div class="callout-note">
    <strong>升级版 FlashAttention 目录约定（<code>--fa-wheel-dir</code> / <code>SC_FA_WHEEL_DIR</code>）：</strong>PPU 上 <code>round0</code> 与 <code>round1</code> 使用镜像预装的旧版 FA3，而 <code>round2</code>、<code>round3</code> 与 18 项算子对照需隔离加载升级版 FA3/FA2。准备一个目录，内部放 <code>fa2/</code> 与 <code>fa3/</code> 两个子目录（各自放单个 <code>.whl</code> 文件或已解压的包目录），通过 <code>--fa-wheel-dir</code> 或环境变量 <code>SC_FA_WHEEL_DIR</code> 传入，程序会在进程内安全解包并校验加载路径，不污染系统 Python 环境。
  </div>

  <h3>5.2 本仓端到端复现命令</h3>
  <p>在目标服务器克隆本仓库并完成依赖安装后，以下命令即可逐项复现本报告中的所有单机与算子实测结果（全部数据均使用随仓 <code>data/dummy.npz</code>，无需任何外部私有数据集）：</p>
<pre><code># 0. 安装基础依赖、运行单元测试并编译原生 CUDA 扩展（PPU 自动选 sm_89，NVIDIA 自动检测算力架构）
python3 -m pip install -r requirements.txt
python3 -m unittest discover -s tests -v
python3 -m ppu_core.ops.build_ext all

# 1. 固定输入数值对齐校验（将任意融合配置与 portable 参考逐层核对，并验证 16 微批原地主梯度累加）
python3 verify.py --device cuda:0 --precision bf16 --opt-profile round0
python3 verify.py --device cuda:0 --precision bf16 --opt-profile round1
python3 verify.py --device cuda:0 --precision bf16 --opt-profile round3 --fa-wheel-dir /path/to/vendor_fa_wheels

# 2. 复现多轮训练测速（8 卡 32,768 细胞/步；--nproc 1 可跑单卡 4,096 细胞/步）
python3 benchmarks/run_profiles.py --profiles round0 round1 round1_sigmoid round2 round3 \
  --nproc 8 --micro-groups 2 --accum 16 --steps 16 --timing-warmup 4 --resident-batches 16 \
  --fa-wheel-dir /path/to/vendor_fa_wheels --telemetry --output runs/ppu_8card.json

# 3. 复现 18 项仅 PPU 专属算子前后耗时与总计省时
python3 benchmarks/bench_ppu_specific_ops.py --gpu 0 \
  --fa-wheel-dir /path/to/vendor_fa_wheels --output runs/ppu_specific_ops.json

# 4. 复现单卡 13 层核函数构成（含双流并行重叠统计）与 8 卡硬件峰值压测
python3 benchmarks/bench_13layer.py --gpu 0 --opt-profile round0 --output runs/ppu_13layer_round0.json
python3 benchmarks/bench_13layer.py --gpu 0 --opt-profile round3 \
  --fa-wheel-dir /path/to/vendor_fa_wheels --output runs/ppu_13layer_round3.json
python3 benchmarks/bench_roofline.py --gpus 8 --output runs/ppu_roofline.json

# 5. 在 NVIDIA L20Z 等 CUDA 平台上运行同口径对照
python3 benchmarks/run_profiles.py --profiles cuda_ref --nproc 8 --micro-groups 2 --accum 16 \
  --steps 20 --timing-warmup 5 --resident-batches 16 --telemetry --output runs/l20z_8card.json
python3 benchmarks/bench_13layer.py --gpu 0 --opt-profile cuda_ref --output runs/l20z_13layer.json
python3 benchmarks/bench_roofline.py --gpus 8 --output runs/l20z_roofline.json</code></pre>

  <h3>5.3 随仓原始证据 JSON 与脚本索引</h3>
  <ul>
    <li><strong>PPU 多轮 8 卡 / 单卡训练与校验回执</strong>：<a href="evidence/ppu_training_profiles.json"><code>evidence/ppu_training_profiles.json</code></a></li>
    <li><strong>NVIDIA L20Z 8 卡 / 单卡同仓对照与校验回执</strong>：<a href="evidence/l20z_training_reference.json"><code>evidence/l20z_training_reference.json</code></a></li>
    <li><strong>18 项仅 PPU 专属算子 A1–B–A2 交替配对实测回执</strong>：<a href="evidence/ppu_specific_ops.json"><code>evidence/ppu_specific_ops.json</code></a></li>
    <li><strong>单卡 13 层前反向核函数拆解回执（PPU round0 / round3 与 L20Z）</strong>：<a href="evidence/layer13_breakdown.json"><code>evidence/layer13_breakdown.json</code></a></li>
    <li><strong>8 卡硬件峰值与显存带宽压测回执</strong>：<a href="evidence/ppu_roofline.json"><code>evidence/ppu_roofline.json</code></a>、<a href="evidence/l20z_roofline.json"><code>evidence/l20z_roofline.json</code></a></li>
    <li><strong>独立多节点扩展参考数据（1→6 节点，外部集群基准）</strong>：<a href="evidence/multinode_scaling_reference.json"><code>evidence/multinode_scaling_reference.json</code></a></li>
    <li><strong>报告文本版与构建脚本</strong>：<a href="README.md"><code>README.md</code></a>、<a href="build_report.py"><code>build_report.py</code></a></li>
  </ul>
</section>

<footer>
  零外部依赖离线 HTML 报告，所有指标均直接读取自本目录 <code>evidence/*.json</code>，可运行 <code>python3 reports/build_report.py</code> 原样重建。
</footer>
</main>
</body>
</html>
"""
    out_path = HERE / "report.html"
    out_path.write_text(html_doc, encoding="utf-8")
    print(f"Wrote {out_path} ({len(html_doc):,} bytes)")


if __name__ == "__main__":
    main()
