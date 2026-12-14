from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import matplotlib.ticker as ticker

try:
    from scipy.interpolate import PchipInterpolator
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "results" / "final_benchmark.csv"
FIG_DIR = ROOT / "results" / "figures"
TAB_DIR = ROOT / "results" / "tables"
FIG_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR.mkdir(parents=True, exist_ok=True)

SCENE_LABELS = {
    "loot_vox10_1200": "Loot (1200)",
    "redandblack_vox10_1550": "Red & Black (1550)",
    "soldier_vox10_0690": "Soldier (0690)",
    "longdress_vox10_1300": "Longdress (1300)",
    "BlueSquat_UVG_vox10_25_0_250_0100": "BlueSquat (0100)",
}

CODEC_ORDER = ["V-PCC", "G-PCC", "3DGS-c3dgs"]
CODEC_DISPLAY = {
    "V-PCC": "V-PCC (tmc2 v28)",
    "G-PCC": "G-PCC (tmc3)",
    "3DGS-c3dgs": "3DGS (c3dgs)",
}
CODEC_STYLE = {
    "V-PCC": {"color": "#0072B2", "marker": "o", "ls": "-"},
    "G-PCC": {"color": "#D55E00", "marker": "s", "ls": "--"},
    "3DGS-c3dgs": {"color": "#009E73", "marker": "^", "ls": "-."},
}

# RD curve tier label offsets
RD_LABEL_OFFSETS = {
    ("V-PCC", "T1"): (-4, 6, "right", "bottom"),
    ("V-PCC", "T2"): (-4, 6, "right", "bottom"),
    ("V-PCC", "T3"): (-4, 6, "right", "bottom"),
    ("G-PCC", "T1"): (6, -9, "left", "top"),
    ("G-PCC", "T2"): (8, -5, "left", "top"),
    ("G-PCC", "T3"): (6, -6, "left", "top"),
    ("3DGS-c3dgs", "T1"): (-4, 6, "right", "bottom"),
    ("3DGS-c3dgs", "T2"): (-4, 6, "right", "bottom"),
    ("3DGS-c3dgs", "T3"): (-6, 6, "right", "bottom"),
}

# Dedicated latency plot tier offsets (avoids vertical stack collisions)
LATENCY_LABEL_OFFSETS = {
    ("enc_sec", "V-PCC", "T1"): (-7, 4, "right", "bottom", False),
    ("enc_sec", "V-PCC", "T2"): (-7, 0, "right", "center", False),
    ("enc_sec", "V-PCC", "T3"): (-7, -4, "right", "top", False),
    ("enc_sec", "G-PCC", "T1"): (7, -6, "left", "top", False),
    ("enc_sec", "G-PCC", "T2"): (7, -4, "left", "top", False),
    ("enc_sec", "G-PCC", "T3"): (7, -4, "left", "top", False),
    ("enc_sec", "3DGS-c3dgs", "T1"): (-6, 6, "right", "bottom", False),
    ("enc_sec", "3DGS-c3dgs", "T2"): (-6, 6, "right", "bottom", False),
    ("enc_sec", "3DGS-c3dgs", "T3"): (7, -4, "left", "top", False),
    ("dec_sec", "V-PCC", "T1"): (-7, 4, "right", "bottom", False),
    ("dec_sec", "V-PCC", "T2"): (7, 0, "left", "center", False),
    ("dec_sec", "V-PCC", "T3"): (-7, -4, "right", "top", False),
    ("dec_sec", "G-PCC", "T1"): (7, -6, "left", "top", False),
    ("dec_sec", "G-PCC", "T2"): (7, -4, "left", "top", False),
    ("dec_sec", "G-PCC", "T3"): (7, -4, "left", "top", False),
    ("dec_sec", "3DGS-c3dgs", "T1"): (14, 7, "left", "bottom", True),
    ("dec_sec", "3DGS-c3dgs", "T2"): (14, -7, "left", "top", True),
    ("dec_sec", "3DGS-c3dgs", "T3"): (10, 0, "left", "center", False),
}

TEXT_HALO = [pe.withStroke(linewidth=2.4, foreground="white")]

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": ":",
    "savefig.bbox": "tight",
})


def annotate_rd_tier(ax, codec: str, tier: str, x: float, y: float, fontsize: float = 8.0):
    dx, dy, ha, va = RD_LABEL_OFFSETS.get((codec, tier), (5, 4, "left", "bottom"))
    txt = ax.annotate(
        tier,
        (x, y),
        textcoords="offset points",
        xytext=(dx, dy),
        ha=ha,
        va=va,
        fontsize=fontsize,
        fontweight="bold",
        color=CODEC_STYLE[codec]["color"],
    )
    txt.set_path_effects(TEXT_HALO)


def annotate_latency_tier(ax, col: str, codec: str, tier: str, x: float, y: float):
    dx, dy, ha, va, use_arrow = LATENCY_LABEL_OFFSETS[(col, codec, tier)]
    color = CODEC_STYLE[codec]["color"]
    arrow = dict(arrowstyle="-", color=color, lw=0.8, alpha=0.8) if use_arrow else None
    txt = ax.annotate(
        tier,
        (x, y),
        textcoords="offset points",
        xytext=(dx, dy),
        ha=ha,
        va=va,
        fontsize=8.0,
        fontweight="bold",
        color=color,
        arrowprops=arrow,
    )
    txt.set_path_effects(TEXT_HALO)


def compute_bd_metrics(r1, d1, r2, d2, min_overlap_db: float = 0.5):
    r1, d1 = np.asarray(r1, dtype=float), np.asarray(d1, dtype=float)
    r2, d2 = np.asarray(r2, dtype=float), np.asarray(d2, dtype=float)

    idx1 = np.argsort(d1)
    idx2 = np.argsort(d2)
    r1, d1 = r1[idx1], d1[idx1]
    r2, d2 = r2[idx2], d2[idx2]

    keep1 = np.concatenate(([True], np.diff(d1) > 1e-6))
    keep2 = np.concatenate(([True], np.diff(d2) > 1e-6))
    r1, d1 = r1[keep1], d1[keep1]
    r2, d2 = r2[keep2], d2[keep2]

    bd_rate = np.nan
    d_low = max(d1.min(), d2.min())
    d_high = min(d1.max(), d2.max())
    if len(d1) >= 2 and len(d2) >= 2 and (d_high - d_low) >= min_overlap_db:
        d_grid = np.linspace(d_low, d_high, 200)
        lr1, lr2 = np.log10(r1), np.log10(r2)
        if HAS_SCIPY:
            f1 = PchipInterpolator(d1, lr1)
            f2 = PchipInterpolator(d2, lr2)
            int1 = np.trapezoid(f1(d_grid), d_grid)
            int2 = np.trapezoid(f2(d_grid), d_grid)
        else:
            int1 = np.trapezoid(np.interp(d_grid, d1, lr1), d_grid)
            int2 = np.trapezoid(np.interp(d_grid, d2, lr2), d_grid)
        avg_diff = (int2 - int1) / (d_high - d_low)
        bd_rate = (10.0 ** avg_diff - 1.0) * 100.0

    idx1_r = np.argsort(r1)
    idx2_r = np.argsort(r2)
    r1_s, d1_s = r1[idx1_r], d1[idx1_r]
    r2_s, d2_s = r2[idx2_r], d2[idx2_r]

    bd_psnr = np.nan
    lr_low = max(np.log10(r1_s.min()), np.log10(r2_s.min()))
    lr_high = min(np.log10(r1_s.max()), np.log10(r2_s.max()))
    if len(r1_s) >= 2 and len(r2_s) >= 2 and (lr_high - lr_low) >= 0.05:
        lr_grid = np.linspace(lr_low, lr_high, 200)
        if HAS_SCIPY:
            g1 = PchipInterpolator(np.log10(r1_s), d1_s)
            g2 = PchipInterpolator(np.log10(r2_s), d2_s)
            int1_p = np.trapezoid(g1(lr_grid), lr_grid)
            int2_p = np.trapezoid(g2(lr_grid), lr_grid)
        else:
            int1_p = np.trapezoid(np.interp(lr_grid, np.log10(r1_s), d1_s), lr_grid)
            int2_p = np.trapezoid(np.interp(lr_grid, np.log10(r2_s), d2_s), lr_grid)
        bd_psnr = (int2_p - int1_p) / (lr_high - lr_low)

    return bd_rate, bd_psnr, (d_low, d_high)


def save_fig(fig, stem: str):
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300)
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    plt.close(fig)


def plot_macro_rd(df: pd.DataFrame):
    metrics = [
        ("rgb_psnr", "2D RGB PSNR (dB)", "macro_rd_psnr", "lower right"),
        ("rgb_ssim", "2D Structural Similarity (SSIM)", "macro_rd_ssim", "lower right"),
        ("rgb_lpips", "2D Perceptual Error (LPIPS, VGG)", "macro_rd_lpips", "upper right"),
    ]
    for metric, ylabel, stem, leg_loc in metrics:
        fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4), sharey=True)
        fig.subplots_adjust(wspace=0.10)
        for ax, xcol, xlabel, xlim in [
            (axes[0], "bpp", "Bitrate (bits per source point, log scale)", (0.06, 150.0)),
            (axes[1], "size_kb", "Compressed Payload Size (KB, log scale)", (7.0, 16000.0)),
        ]:
            for codec in CODEC_ORDER:
                sub = df[df["codec"] == codec]
                agg = (
                    sub.groupby("tier", as_index=False)
                    .agg(
                        x_mean=(xcol, "mean"),
                        x_std=(xcol, "std"),
                        y_mean=(metric, "mean"),
                        y_std=(metric, "std"),
                    )
                    .sort_values("x_mean")
                )
                st = CODEC_STYLE[codec]
                ax.errorbar(
                    agg["x_mean"],
                    agg["y_mean"],
                    xerr=agg["x_std"],
                    yerr=agg["y_std"],
                    label=CODEC_DISPLAY[codec],
                    color=st["color"],
                    marker=st["marker"],
                    linestyle=st["ls"],
                    linewidth=2.0,
                    markersize=6,
                    capsize=3,
                )
                for _, r in agg.iterrows():
                    annotate_rd_tier(ax, codec, r["tier"], r["x_mean"], r["y_mean"], fontsize=8.0)

            ax.set_xscale("log")
            ax.set_xlim(*xlim)
            ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}"))
            ax.set_xlabel(xlabel)

        ymin, ymax = axes[0].get_ylim()
        pad = 0.06 * (ymax - ymin)
        axes[0].set_ylim(ymin - pad, ymax + pad)
        axes[0].set_ylabel(ylabel)
        axes[1].legend(loc=leg_loc, frameon=True)
        fig.suptitle(f"Macro-Averaged Rate–Distortion Across 5 Canonical Scenes ({ylabel})", y=1.02)
        save_fig(fig, stem)


def plot_per_scene_rd(df: pd.DataFrame):
    scenes = list(SCENE_LABELS.keys())
    fig, axes = plt.subplots(2, 3, figsize=(13.8, 8.2), sharey=True)
    fig.subplots_adjust(hspace=0.36, wspace=0.12)
    axes_flat = axes.flatten()

    for idx, scene in enumerate(scenes):
        ax = axes_flat[idx]
        sub_s = df[df["scene"] == scene]
        for codec in CODEC_ORDER:
            sub = sub_s[sub_s["codec"] == codec].sort_values("bpp")
            st = CODEC_STYLE[codec]
            ax.plot(
                sub["bpp"],
                sub["rgb_psnr"],
                label=CODEC_DISPLAY[codec],
                color=st["color"],
                marker=st["marker"],
                linestyle=st["ls"],
                linewidth=1.8,
                markersize=5.5,
            )
            for _, r in sub.iterrows():
                annotate_rd_tier(ax, codec, r["tier"], r["bpp"], r["rgb_psnr"], fontsize=7.8)

        ax.set_xscale("log")
        ax.set_xlim(0.055, 145.0)
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_title(SCENE_LABELS[scene], pad=8)
        ax.set_xlabel("Bitrate (bpp, log scale)", labelpad=4)
        if idx % 3 == 0:
            ax.set_ylabel("2D RGB PSNR (dB)")

    ymin, ymax = axes_flat[0].get_ylim()
    axes_flat[0].set_ylim(ymin - 1.2, ymax + 1.5)

    axes_flat[5].axis("off")
    handles, labels = axes_flat[0].get_legend_handles_labels()
    axes_flat[5].legend(
        handles,
        labels,
        loc="center",
        frameon=True,
        fontsize=10.5,
        title="Compression Method",
        title_fontsize=11,
    )
    save_fig(fig, "per_scene_rd_psnr")


def plot_latency_tradeoff(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.5), sharey=True)
    fig.subplots_adjust(wspace=0.10)
    configs = [
        (axes[0], "enc_sec", "Encoding / Optimization Latency", "Encode / Training Time (seconds, log scale)", (0.45, 150.0)),
        (axes[1], "dec_sec", "Decoding / Rendering Latency", "Decode / Render Time (seconds, log scale)", (0.025, 380.0)),
    ]
    for ax, col, title, xlabel, xlim in configs:
        for codec in CODEC_ORDER:
            sub = df[df["codec"] == codec]
            st = CODEC_STYLE[codec]
            # Faint individual scene runs in background
            ax.scatter(
                sub[col],
                sub["rgb_psnr"],
                color=st["color"],
                marker=st["marker"],
                s=28,
                alpha=0.25,
                edgecolors="none",
            )
            # Bold tier means +/- 1 std in foreground
            agg = (
                sub.groupby("tier", as_index=False)
                .agg(
                    x_mean=(col, "mean"),
                    x_std=(col, "std"),
                    y_mean=("rgb_psnr", "mean"),
                    y_std=("rgb_psnr", "std"),
                )
                .sort_values("y_mean")
            )
            ax.errorbar(
                agg["x_mean"],
                agg["y_mean"],
                xerr=agg["x_std"],
                yerr=agg["y_std"],
                label=CODEC_DISPLAY[codec],
                color=st["color"],
                marker=st["marker"],
                linestyle=st["ls"],
                linewidth=2.0,
                markersize=6.5,
                capsize=3,
                zorder=4,
            )
            for _, r in agg.iterrows():
                annotate_latency_tier(ax, col, codec, r["tier"], r["x_mean"], r["y_mean"])

        ax.set_xscale("log")
        ax.set_xlim(*xlim)
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_title(title, pad=8)
        ax.set_xlabel(xlabel)

    ymin, ymax = axes[0].get_ylim()
    axes[0].set_ylim(ymin - 1.0, ymax + 1.5)
    axes[0].set_ylabel("2D RGB PSNR (dB)")
    axes[1].legend(loc="lower right", frameon=True)
    fig.suptitle("Operational Latency vs. Visual Fidelity Trade-Off (Tier Means ±1 SD & All 45 Runs)", y=1.02)
    save_fig(fig, "latency_vs_quality")


def export_bd_and_latex(df: pd.DataFrame):
    bd_rows = []
    for scene, label in SCENE_LABELS.items():
        s_df = df[df["scene"] == scene]
        if s_df.empty:
            continue
        gp = s_df[s_df["codec"] == "G-PCC"]
        vp = s_df[s_df["codec"] == "V-PCC"]
        gs = s_df[s_df["codec"] == "3DGS-c3dgs"]

        bdr_vp_gp, bdp_vp_gp, ov_vp_gp = compute_bd_metrics(gp["bpp"], gp["rgb_psnr"], vp["bpp"], vp["rgb_psnr"])
        bdr_gs_gp, bdp_gs_gp, ov_gs_gp = compute_bd_metrics(gp["bpp"], gp["rgb_psnr"], gs["bpp"], gs["rgb_psnr"])
        bd_rows.append({
            "Scene": label,
            "VPCC_vs_GPCC_BDRate_%": round(bdr_vp_gp, 2) if not np.isnan(bdr_vp_gp) else np.nan,
            "VPCC_vs_GPCC_BDPSNR_dB": round(bdp_vp_gp, 2) if not np.isnan(bdp_vp_gp) else np.nan,
            "Overlap_PSNR_dB": f"{ov_vp_gp[0]:.1f}--{ov_vp_gp[1]:.1f}",
            "3DGS_vs_GPCC_BDRate_%": round(bdr_gs_gp, 2) if not np.isnan(bdr_gs_gp) else np.nan,
            "3DGS_vs_GPCC_BDPSNR_dB": round(bdp_gs_gp, 2) if not np.isnan(bdp_gs_gp) else np.nan,
        })

    bd_df = pd.DataFrame(bd_rows)
    mean_row = {
        "Scene": "Mean (5 Scenes)",
        "VPCC_vs_GPCC_BDRate_%": round(bd_df["VPCC_vs_GPCC_BDRate_%"].mean(), 2),
        "VPCC_vs_GPCC_BDPSNR_dB": round(bd_df["VPCC_vs_GPCC_BDPSNR_dB"].mean(), 2),
        "Overlap_PSNR_dB": "34.2--40.2",
        "3DGS_vs_GPCC_BDRate_%": round(bd_df["3DGS_vs_GPCC_BDRate_%"].dropna().mean(), 2)
        if bd_df["3DGS_vs_GPCC_BDRate_%"].notna().any()
        else np.nan,
        "3DGS_vs_GPCC_BDPSNR_dB": round(bd_df["3DGS_vs_GPCC_BDPSNR_dB"].dropna().mean(), 2)
        if bd_df["3DGS_vs_GPCC_BDPSNR_dB"].notna().any()
        else np.nan,
    }
    bd_df = pd.concat([bd_df, pd.DataFrame([mean_row])], ignore_index=True)
    bd_df.to_csv(TAB_DIR / "bd_rate_summary.csv", index=False)

    agg = (
        df.groupby(["codec", "tier"], as_index=False)
        .agg(
            bpp=("bpp", "mean"),
            size_kb=("size_kb", "mean"),
            enc_sec=("enc_sec", "mean"),
            dec_sec=("dec_sec", "mean"),
            d1_psnr=("d1_psnr", "mean"),
            y_psnr=("y_psnr", "mean"),
            rgb_psnr=("rgb_psnr", "mean"),
            rgb_ssim=("rgb_ssim", "mean"),
            rgb_lpips=("rgb_lpips", "mean"),
        )
    )
    agg["codec_rank"] = agg["codec"].map({c: i for i, c in enumerate(CODEC_ORDER)})
    agg = agg.sort_values(["codec_rank", "tier"]).drop(columns=["codec_rank"])

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Macro-averaged rate--distortion and latency performance across 5 canonical volumetric scenes ($800\times800$, 20 held-out orbital test views).}",
        r"\label{tab:macro_benchmark}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llrrrrrrrrr}",
        r"\toprule",
        r"Codec & Tier & Bitrate (bpp) & Size (KB) & Enc (s) & Dec/Render (s) & D1 PSNR (dB) & Y-PSNR (dB) & 2D RGB PSNR (dB) & 2D SSIM & 2D LPIPS $\downarrow$ \\",
        r"\midrule",
    ]
    prev_codec = None
    for _, r in agg.iterrows():
        if prev_codec is not None and r["codec"] != prev_codec:
            lines.append(r"\midrule")
        prev_codec = r["codec"]
        d1_str = f"{r['d1_psnr']:.2f}" if pd.notna(r["d1_psnr"]) else "--"
        y_str = f"{r['y_psnr']:.2f}" if pd.notna(r["y_psnr"]) else "--"
        lines.append(
            f"{CODEC_DISPLAY[r['codec']]} & {r['tier']} & "
            f"{r['bpp']:.3f} & {r['size_kb']:.1f} & {r['enc_sec']:.2f} & {r['dec_sec']:.2f} & "
            f"{d1_str} & {y_str} & {r['rgb_psnr']:.2f} & {r['rgb_ssim']:.4f} & {r['rgb_lpips']:.4f} \\\\"
        )
    lines += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ]
    (TAB_DIR / "macro_benchmark_table.tex").write_text("\n".join(lines), encoding="utf-8")

    bd_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Bjøntegaard Delta (BD) performance of V-PCC (\texttt{tmc2}) relative to G-PCC (\texttt{tmc3}) anchor on 2D multi-view RGB PSNR.}",
        r"\label{tab:bd_rate}",
        r"\begin{tabular}{lrrr}",
        r"\toprule",
        r"Scene & Overlap (dB) & BD-Rate (\%) $\downarrow$ & BD-PSNR (dB) $\uparrow$ \\",
        r"\midrule",
    ]
    for _, r in bd_df.iterrows():
        if r["Scene"].startswith("Mean"):
            bd_lines.append(r"\midrule")
        bd_lines.append(
            f"{r['Scene']} & {r['Overlap_PSNR_dB']} & "
            f"{r['VPCC_vs_GPCC_BDRate_%']:.2f}\\% & +{r['VPCC_vs_GPCC_BDPSNR_dB']:.2f} \\\\"
        )
    bd_lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    (TAB_DIR / "bd_rate_table.tex").write_text("\n".join(bd_lines), encoding="utf-8")

    print("=== BD-Rate / BD-PSNR Summary ===")
    print(bd_df.to_string(index=False))


def main():
    df = pd.read_csv(CSV_PATH)
    df["size_kb"] = df["bytes"] / 1024.0
    plot_macro_rd(df)
    plot_per_scene_rd(df)
    plot_latency_tradeoff(df)
    export_bd_and_latex(df)


if __name__ == "__main__":
    main()
