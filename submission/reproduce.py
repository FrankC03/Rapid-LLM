#!/usr/bin/env python3
"""ECE201C Project 3 (block diffusion LLM in RAPID-LLM): one-shot reproduction.

Runs every experiment in the presentation and regenerates
  submission/results/*.csv      raw numbers
  submission/results/summary.md tables quoted on the slides
  submission/plots/*.png        figures on the slides

Usage (from the repository root, after the setup in submission/README.md):
  python submission/reproduce.py            # everything (~10 min on 8 cores)
  python submission/reproduce.py --jobs 4   # fewer worker processes
  python submission/reproduce.py --only checks,eval   # re-run a subset; summary.md is reassembled
"""

from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "scripts"))

import pandas as pd  # noqa: E402

from rapid_runner import HW_A100, HW_H100, LLAMA_8B, REPO, make_model_dict, run_job  # noqa: E402

RESULTS = os.path.join(HERE, "results")
PLOTS = os.path.join(HERE, "plots")

DEFAULT_DIFF = dict(block_size=8, rounds_per_block=4, commit_pass=True, commit_pass_output_head=False, kv_cache=True)

# Palette (validated reference categorical order, light mode)
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
AR_COLOR = "#555555"
INK = "#191919"
INK2 = "#666666"
GRID = "#e6e6e6"


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def diff(**kw):
    d = dict(DEFAULT_DIFF)
    d.update(kw)
    return d


def full_job(tag, *, hw=HW_A100, base=LLAMA_8B, B, S, O, diffusion=None, **extra):
    return dict(
        kind="full",
        tag=tag,
        hw=hw,
        hw_name=os.path.basename(hw).replace(".yaml", ""),
        model=make_model_dict(base, batch=B, prompt=S, output=O, diffusion=diffusion,
                              model_overrides=extra.pop("model_overrides", None),
                              attention_overrides=extra.pop("attention_overrides", None)),
        mode="AR" if diffusion is None else "diffusion",
        b=(diffusion or {}).get("block_size", 1),
        R=(diffusion or {}).get("rounds_per_block", 1),
        commit=(diffusion or {}).get("commit_pass", False),
        commit_head=(diffusion or {}).get("commit_pass_output_head", False),
        kv_cache=(diffusion or {}).get("kv_cache", True),
        **extra,
    )


def call_job(tag, *, hw=HW_A100, base=LLAMA_8B, B, q, ctx, head=True, model_overrides=None,
             attention_overrides=None, **extra):
    # prompt/output only matter for building the timing object
    return dict(
        kind="call",
        tag=tag,
        hw=hw,
        hw_name=os.path.basename(hw).replace(".yaml", ""),
        model=make_model_dict(base, batch=B, prompt=max(1, ctx - 1), output=1,
                              model_overrides=model_overrides, attention_overrides=attention_overrides),
        B=B,
        q=q,
        ctx=ctx,
        head=head,
        **extra,
    )


def run_all(jobs, n_jobs):
    t0 = time.time()
    ctx = mp.get_context("spawn")
    out = []
    with ctx.Pool(n_jobs) as pool:
        for i, r in enumerate(pool.imap(run_job, jobs, chunksize=1)):
            out.append(r)
            if "error" in r:
                print(f"   !! job {r.get('tag')} failed: {r['error']}")
            if (i + 1) % 10 == 0 or i + 1 == len(jobs):
                print(f"   {i + 1}/{len(jobs)} jobs done ({time.time() - t0:.0f}s)")
    return pd.DataFrame(out)


def save(df, name):
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, name)
    df.to_csv(path, index=False)
    print(f"   wrote {os.path.relpath(path, REPO)}")


def style(ax, title=None, xlabel=None, ylabel=None):
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#999999")
    ax.tick_params(colors=INK2, labelsize=10)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, color=INK, fontsize=12, loc="left")
    if xlabel:
        ax.set_xlabel(xlabel, color=INK2, fontsize=10)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK2, fontsize=10)


def savefig(fig, name):
    os.makedirs(PLOTS, exist_ok=True)
    path = os.path.join(PLOTS, name)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"   wrote {os.path.relpath(path, REPO)}")


# ----------------------------------------------------------------------------
# E0: correctness checks
# ----------------------------------------------------------------------------
def exp_checks(n_jobs, md):
    print("[E0] correctness checks")
    jobs = [full_job("readme_default", B=1, S=1024, O=1024)]
    for B in (1, 16, 64):
        jobs.append(full_job("ar", B=B, S=512, O=128))
        jobs.append(full_job("q1", B=B, S=512, O=128,
                             diffusion=diff(block_size=1, rounds_per_block=1, commit_pass=False)))
    df = run_all(jobs, n_jobs)
    save(df, "e0_checks.csv")
    readme = df[df.tag == "readme_default"].iloc[0]
    md.append("## E0. Correctness checks\n")
    md.append(f"- Unmodified default Llama-3.1-8B config (B=1, S=1024, O=1024): decode = "
              f"{readme.decode_time:.4f} s, prefill = {readme.prefill_time:.4f} s "
              f"(README of the course branch: 12.4618 s / 0.0661 s).\n")
    md.append("- Diffusion with b = 1, R = 1, no commit pass (q = 1) vs. normal AR decode (S=512, O=128):\n")
    md.append("| B | AR decode (s) | q=1 diffusion decode (s) | abs diff | AR peak GiB | q=1 peak GiB |")
    md.append("|---|---|---|---|---|---|")
    for B in (1, 16, 64):
        a = df[(df.tag == "ar") & (df.batch == B)].iloc[0]
        d = df[(df.tag == "q1") & (df.batch == B)].iloc[0]
        md.append(f"| {B} | {a.decode_time:.6f} | {d.decode_time:.6f} | {abs(a.decode_time - d.decode_time):.1e} | "
                  f"{a.peak_mem_gib:.2f} | {d.peak_mem_gib:.2f} |")
    md.append("")


# ----------------------------------------------------------------------------
# E1: required evaluation
# ----------------------------------------------------------------------------
def exp_eval(n_jobs, md):
    print("[E1] required evaluation: B=1/16/64, S=512, O=128/256, b=8, R=4")
    jobs = []
    for B in (1, 16, 64):
        for O in (128, 256):
            jobs.append(full_job("eval", B=B, S=512, O=O))
            jobs.append(full_job("eval", B=B, S=512, O=O, diffusion=diff()))
    df = run_all(jobs, n_jobs)
    save(df, "e1_required_eval.csv")

    md.append("## E1. Required evaluation (Llama-3.1-8B, 1x A100 80GB, S=512, b=8, R=4, commit pass on)\n")
    md.append("| B | O | mode | total (s) | prefill (s) | decode (s) | TTFT (s) | model calls | decode TFLOP | peak mem (GiB) | decode-phase peak (GiB) | decode tok/s | speedup (total) |")
    md.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for B in (1, 16, 64):
        for O in (128, 256):
            a = df[(df.batch == B) & (df.output == O) & (df["mode"] == "AR")].iloc[0]
            for m in ("AR", "diffusion"):
                r = df[(df.batch == B) & (df.output == O) & (df["mode"] == m)].iloc[0]
                md.append(
                    f"| {B} | {O} | {m} | {r.total_time:.3f} | {r.prefill_time:.3f} | {r.decode_time:.3f} | "
                    f"{r.ttft:.3f} | {int(r.stat_model_calls)} | {r.stat_decode_flops / 1e12:.1f} | "
                    f"{r.peak_mem_gib:.2f} | {r.decode_peak_gib:.3f} | {r.decode_tok_s:.0f} | {a.total_time / r.total_time:.2f}x |")
    md.append("")

    # plot: total time grouped bars
    import matplotlib.pyplot as plt
    import numpy as np

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, O in zip(axes, (128, 256)):
        xs = np.arange(3)
        w = 0.36
        a = [df[(df.batch == B) & (df.output == O) & (df["mode"] == "AR")].iloc[0] for B in (1, 16, 64)]
        d = [df[(df.batch == B) & (df.output == O) & (df["mode"] == "diffusion")].iloc[0] for B in (1, 16, 64)]
        ax.bar(xs - w / 2 - 0.01, [r.total_time for r in a], w, color=AR_COLOR, label="AR (1 token / call)")
        ax.bar(xs + w / 2 + 0.01, [r.total_time for r in d], w, color=C[0], label="Block diffusion (b=8, R=4)")
        for i in range(3):
            sp = a[i].total_time / d[i].total_time
            ax.text(xs[i] + w / 2, d[i].total_time, f"{sp:.2f}x", ha="center", va="bottom", fontsize=9, color=INK)
        ax.set_xticks(xs, [f"B={B}" for B in (1, 16, 64)])
        style(ax, title=f"Output O = {O}", ylabel="total time, prefill + decode (s)")
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    fig.suptitle("Required evaluation: Llama-3.1-8B, A100 80GB, prompt 512 (label = AR time / diffusion time)",
                 fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    savefig(fig, "e1_required_eval.png")
    plt.close(fig)


# ----------------------------------------------------------------------------
# E2: cost of one call vs q  (why extra positions are ~free at small batch)
# ----------------------------------------------------------------------------
def exp_call_cost(n_jobs, md):
    print("[E2] one-call cost vs q")
    qs = [1, 2, 4, 8, 16, 32, 64, 128, 256]
    jobs = []
    for hw in (HW_A100, HW_H100):
        for B in (1, 16, 64):
            for q in qs:
                jobs.append(call_job("callq", hw=hw, B=B, q=q, ctx=512 + q))
    df = run_all(jobs, n_jobs)
    df["time_per_pos_ms"] = 1e3 * df.call_time / df.q
    df["rel_to_q1"] = 0.0
    for (hw, B), g in df.groupby(["hw_name", "B"]):
        base = g[g.q == 1].call_time.iloc[0]
        df.loc[g.index, "rel_to_q1"] = g.call_time / base
    df["arith_intensity"] = df.call_flops / df.call_hbm_bytes
    save(df, "e2_call_cost_vs_q.csv")

    md.append("## E2. One call vs q (positions per sequence per call), S=512, A100\n")
    md.append("| B | " + " | ".join(f"q={q}" for q in qs) + " |")
    md.append("|---|" + "---|" * len(qs))
    a100 = df[df.hw_name == "a100_80GB_1gpu"]
    for B in (1, 16, 64):
        g = a100[a100.B == B].sort_values("q")
        md.append(f"| {B} (ms) | " + " | ".join(f"{1e3 * t:.1f}" for t in g.call_time) + " |")
    md.append("")
    md.append("Call time relative to q = 1 (how much an extra position costs):\n")
    md.append("| B | " + " | ".join(f"q={q}" for q in qs) + " |")
    md.append("|---|" + "---|" * len(qs))
    for B in (1, 16, 64):
        g = a100[a100.B == B].sort_values("q")
        md.append(f"| {B} | " + " | ".join(f"{x:.2f}" for x in g.rel_to_q1) + " |")
    md.append("")

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for i, B in enumerate((1, 16, 64)):
        g = a100[a100.B == B].sort_values("q")
        ax.plot(g.q * B, g.rel_to_q1, marker="o", ms=5, lw=2, color=C[i], label=f"B = {B}")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=2)
    ax.set_yticks([1, 2, 4, 8, 16, 32, 64], ["1x", "2x", "4x", "8x", "16x", "32x", "64x"])
    ax.axhline(1.0, color="#999999", lw=1, ls="--")
    # BF16 GEMM with M rows over a K x N weight: 2MKN FLOPs / ~2KN bytes = M FLOP/byte,
    # so the A100 ridge (312 TFLOP/s / 2.13 TB/s) sits at M ~ 146 rows.
    ridge = 312e12 / (1986 * 2**30)
    ax.axvline(ridge, color="#999999", lw=1, ls=":")
    ax.text(ridge * 1.1, 24, f"A100 ridge\nB*q ~ {ridge:.0f} rows", fontsize=9, color=INK2, va="top")
    style(ax, title="Cost of one call vs rows per call (A100, S=512)",
          xlabel="rows per call = B x q (log2)", ylabel="call time / call time at q=1")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout()
    savefig(fig, "e2_call_cost_vs_rows.png")
    plt.close(fig)


# ----------------------------------------------------------------------------
# E3: (b, R) sweep
# ----------------------------------------------------------------------------
BR_GRID = [(b, R) for b in (4, 8, 16, 32) for R in (2, 4, 8) if R < b]


def exp_br_sweep(n_jobs, md):
    print("[E3] (b, R) sweep, B=1/16/64, S=512, O=256")
    jobs = []
    for B in (1, 16, 64):
        jobs.append(full_job("br", B=B, S=512, O=256))
        for b, R in BR_GRID:
            jobs.append(full_job("br", B=B, S=512, O=256, diffusion=diff(block_size=b, rounds_per_block=R)))
    df = run_all(jobs, n_jobs)
    df["decode_speedup"] = 0.0
    for B in (1, 16, 64):
        a = df[(df.batch == B) & (df["mode"] == "AR")].decode_time.iloc[0]
        df.loc[df.batch == B, "decode_speedup"] = a / df.loc[df.batch == B, "decode_time"]
    save(df, "e3_bR_sweep.csv")

    md.append("## E3. (b, R) sweep: decode speedup over AR (S=512, O=256, commit pass on)\n")
    md.append("| b | R | calls | (R+1)/b calls per token | B=1 | B=16 | B=64 |")
    md.append("|---|---|---|---|---|---|---|")
    for b, R in BR_GRID:
        row = df[(df["mode"] == "diffusion") & (df.b == b) & (df.R == R)]
        sp = [row[row.batch == B].decode_speedup.iloc[0] for B in (1, 16, 64)]
        calls = int(row.stat_model_calls.iloc[0])
        md.append(f"| {b} | {R} | {calls} | {(R + 1) / b:.3f} | " + " | ".join(f"{s:.2f}x" for s in sp) + " |")
    md.append("")

    import matplotlib.pyplot as plt
    import numpy as np

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    bs = (4, 8, 16, 32)
    Rs = (2, 4, 8)
    for ax, B in zip(axes, (1, 16, 64)):
        grid = np.full((len(Rs), len(bs)), np.nan)
        for i, R in enumerate(Rs):
            for j, b in enumerate(bs):
                row = df[(df["mode"] == "diffusion") & (df.b == b) & (df.R == R) & (df.batch == B)]
                if len(row):
                    grid[i, j] = row.decode_speedup.iloc[0]
        # diverging around 1.0 (orange = AR wins, blue = diffusion wins)
        from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

        cmap = LinearSegmentedColormap.from_list("div", ["#e76624", "#f3f3f3", "#257de0"])
        norm = TwoSlopeNorm(vcenter=1.0, vmin=0.2, vmax=max(5.0, np.nanmax(grid)))
        ax.imshow(grid, cmap=cmap, norm=norm, aspect="auto")
        for i in range(len(Rs)):
            for j in range(len(bs)):
                v = grid[i, j]
                ax.text(j, i, "R>=b" if np.isnan(v) else f"{v:.2f}x", ha="center", va="center", fontsize=9,
                        color=INK if np.isnan(v) or 0.5 < v < 3.5 else "white")
        ax.set_xticks(range(len(bs)), [f"b={b}" for b in bs])
        ax.set_yticks(range(len(Rs)), [f"R={R}" for R in Rs])
        ax.set_title(f"B = {B}", color=INK, fontsize=11, loc="left")
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(colors=INK2, length=0)
    fig.suptitle("Decode speedup of block diffusion over AR (>1 = diffusion faster), S=512, O=256, A100",
                 fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    savefig(fig, "e3_bR_heatmap.png")
    plt.close(fig)


# ----------------------------------------------------------------------------
# E4: batch sweep, crossover where AR catches up (A100 and H100)
# ----------------------------------------------------------------------------
BATCHES = [1, 2, 4, 8, 16, 32, 64, 128, 256]
SERIES = [(8, 2), (8, 4), (16, 4), (32, 8)]


def crossover(B_list, speedups):
    """Batch where the speedup crosses 1.0 (log-linear interpolation), or None."""
    for (b0, s0), (b1, s1) in zip(zip(B_list, speedups), zip(B_list[1:], speedups[1:])):
        if s0 >= 1.0 > s1:
            t = (s0 - 1.0) / (s0 - s1)
            return 2 ** (math.log2(b0) + t * (math.log2(b1) - math.log2(b0)))
    return None


def exp_batch(n_jobs, md):
    print("[E4] batch sweep (A100 + H100), S=512, O=256")
    jobs = []
    for hw in (HW_A100, HW_H100):
        for B in BATCHES:
            jobs.append(full_job("batch", hw=hw, B=B, S=512, O=256))
            series = SERIES if hw == HW_A100 else [(8, 4)]
            for b, R in series:
                jobs.append(full_job("batch", hw=hw, B=B, S=512, O=256, diffusion=diff(block_size=b, rounds_per_block=R)))
    df = run_all(jobs, n_jobs)
    df["decode_speedup"] = 0.0
    for (hw, B), g in df.groupby(["hw_name", "batch"]):
        a = g[g["mode"] == "AR"].decode_time.iloc[0]
        df.loc[g.index, "decode_speedup"] = a / g.decode_time
    save(df, "e4_batch_sweep.csv")

    md.append("## E4. Batch sweep: decode tokens/s and where AR catches up (S=512, O=256)\n")
    md.append("| hardware | schedule | " + " | ".join(f"B={B}" for B in BATCHES) + " | crossover B* |")
    md.append("|---|---|" + "---|" * len(BATCHES) + "---|")
    for hw_name, series in (("a100_80GB_1gpu", SERIES), ("H100_SXM5_80GB", [(8, 4)])):
        g = df[(df.hw_name == hw_name) & (df["mode"] == "AR")].sort_values("batch")
        md.append(f"| {hw_name} | AR tok/s | " + " | ".join(f"{x:.0f}" for x in g.decode_tok_s) + " | - |")
        for b, R in series:
            g = df[(df.hw_name == hw_name) & (df["mode"] == "diffusion") & (df.b == b) & (df.R == R)].sort_values("batch")
            x = crossover(list(g.batch), list(g.decode_speedup))
            md.append(f"| {hw_name} | b={b},R={R} speedup | " + " | ".join(f"{s:.2f}x" for s in g.decode_speedup)
                      + f" | {'~%.0f' % x if x else 'none'} |")
    md.append("")

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    ax = axes[0]
    a100 = df[df.hw_name == "a100_80GB_1gpu"]
    for i, (b, R) in enumerate(SERIES):
        g = a100[(a100["mode"] == "diffusion") & (a100.b == b) & (a100.R == R)].sort_values("batch")
        ax.plot(g.batch, g.decode_speedup, marker="o", ms=5, lw=2, color=C[i], label=f"b={b}, R={R}")
    ax.axhline(1.0, color=AR_COLOR, lw=1.2, ls="--")
    ax.text(1, 1.04, "AR", color=INK2, fontsize=9)
    ax.set_xscale("log", base=2)
    style(ax, title="A100: decode speedup over AR vs batch", xlabel="batch B (log2)", ylabel="AR decode time / diffusion")
    ax.legend(frameon=False, fontsize=9)

    ax = axes[1]
    for i, (hw_name, label) in enumerate((("a100_80GB_1gpu", "A100"), ("H100_SXM5_80GB", "H100"))):
        g = df[(df.hw_name == hw_name) & (df["mode"] == "diffusion") & (df.b == 8) & (df.R == 4)].sort_values("batch")
        ax.plot(g.batch, g.decode_speedup, marker="o", ms=5, lw=2, color=C[i], label=f"{label}, b=8 R=4")
        x = crossover(list(g.batch), list(g.decode_speedup))
        if x:
            ax.axvline(x, color=C[i], lw=1, ls=":")
            ax.text(x * 1.06, 1.45 - 0.1 * i, f"{label} B* ~ {x:.0f}", color=INK, fontsize=9)
    ax.axhline(1.0, color=AR_COLOR, lw=1.2, ls="--")
    ax.set_xscale("log", base=2)
    style(ax, title="Hardware: crossover batch B*", xlabel="batch B (log2)", ylabel="AR decode time / diffusion")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    savefig(fig, "e4_batch_crossover.png")
    plt.close(fig)


# ----------------------------------------------------------------------------
# E5: prompt length (long context) and max batch
#     Decode phase only: RAPID-LLM prices prefill GEMMs tile by tile, which takes
#     hours at B*S ~ 2M rows; decode time and the decode-phase peak do not need it.
# ----------------------------------------------------------------------------
PROMPTS = (2048, 8192, 32768, 131072)
PROMPT_BATCHES = (1, 2, 4, 8, 16, 32, 64)


def exp_prompt(n_jobs, md):
    print("[E5] prompt length S=2K/8K/32K/128K, O=128 (decode phase only)")
    jobs = []
    for S in PROMPTS:
        for B in PROMPT_BATCHES:
            for d in (None, diff()):
                j = full_job("prompt", B=B, S=S, O=128, diffusion=d)
                j["kind"] = "decode"
                jobs.append(j)
    df = run_all(jobs, n_jobs)
    df["decode_speedup"] = 0.0
    for (S, B), g in df.groupby(["prompt", "batch"]):
        a = g[g["mode"] == "AR"].decode_time.iloc[0]
        df.loc[g.index, "decode_speedup"] = a / g.decode_time
    save(df, "e5_prompt_length.csv")

    md.append("## E5. Long prompts (O=128, b=8, R=4, A100 80 GB, decode phase only)\n")
    md.append("Decode speedup of diffusion over AR; decode-phase peak memory in GiB; (OOM) = over 80 GiB.\n")
    md.append("| S | " + " | ".join(f"B={B}" for B in PROMPT_BATCHES) + " | max batch (AR = diffusion) |")
    md.append("|---|" + "---|" * len(PROMPT_BATCHES) + "---|")
    for S in PROMPTS:
        g = df[(df.prompt == S) & (df["mode"] == "diffusion")].sort_values("batch")
        ga = df[(df.prompt == S) & (df["mode"] == "AR")].sort_values("batch")
        # decode peak is linear in B: peak(B) = a + c*B -> largest B under 80 GiB
        p1 = ga[ga.batch == 1].decode_peak_gib.iloc[0]
        p2 = ga[ga.batch == 2].decode_peak_gib.iloc[0]
        c = p2 - p1
        mb = int((80.0 - (p1 - c)) // c)
        pd1 = g[g.batch == 1].decode_peak_gib.iloc[0]
        pd2 = g[g.batch == 2].decode_peak_gib.iloc[0]
        mbd = int((80.0 - (pd1 - (pd2 - pd1))) // (pd2 - pd1))
        cells = []
        for B in PROMPT_BATCHES:
            r = g[g.batch == B].iloc[0]
            cells.append(f"{r.decode_speedup:.2f}x, {r.decode_peak_gib:.1f}{' (OOM)' if r.mem_exceeded else ''}")
        md.append(f"| {S} | " + " | ".join(cells) + f" | {mb} / {mbd} |")
    md.append("")

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    for i, S in enumerate(PROMPTS):
        g = df[(df.prompt == S) & (df["mode"] == "diffusion")].sort_values("batch")
        ok = g[~g.mem_exceeded.astype(bool)]
        bad = g[g.mem_exceeded.astype(bool)]
        lab = f"S = {S // 1024}K"
        ax.plot(ok.batch, ok.decode_speedup, marker="o", ms=5, lw=2, color=C[i], label=lab)
        if len(bad):
            ax.plot(bad.batch, bad.decode_speedup, marker="x", ms=7, lw=1, ls=":", color=C[i])
    ax.axhline(1.0, color=AR_COLOR, lw=1.2, ls="--")
    ax.set_xscale("log", base=2)
    style(ax, title="Decode speedup over AR vs batch, by prompt length",
          xlabel="batch B (log2)   x = KV cache does not fit in 80 GB", ylabel="AR decode time / diffusion (b=8, R=4)")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    savefig(fig, "e5_prompt_length.png")
    plt.close(fig)


# ----------------------------------------------------------------------------
# E6: schedule ablations (commit pass, LM head in commit pass, no KV cache)
# ----------------------------------------------------------------------------
def exp_ablation(n_jobs, md):
    print("[E6] schedule ablations, S=512, O=256, b=8, R=4")
    variants = [
        ("AR", None),
        ("default: commit pass, no head", diff()),
        ("commit pass with LM head", diff(commit_pass_output_head=True)),
        ("no commit pass (KV from last round)", diff(commit_pass=False)),
        ("no KV cache (LLaDA-style)", diff(kv_cache=False)),
    ]
    jobs = []
    for B in (1, 16, 64):
        for name, d in variants:
            jobs.append(full_job("ablation", B=B, S=512, O=256, diffusion=d, variant=name))
    df = run_all(jobs, n_jobs)
    save(df, "e6_ablation.csv")
    md.append("## E6. Schedule ablations (S=512, O=256, b=8, R=4): decode time in seconds (speedup vs AR)\n")
    md.append("| variant | calls | B=1 | B=16 | B=64 | peak GiB (B=64) |")
    md.append("|---|---|---|---|---|---|")
    for name, _ in variants:
        cells = []
        for B in (1, 16, 64):
            a = df[(df.batch == B) & (df.variant == "AR")].decode_time.iloc[0]
            r = df[(df.batch == B) & (df.variant == name)].iloc[0]
            cells.append(f"{r.decode_time:.3f} ({a / r.decode_time:.2f}x)")
        r64 = df[(df.batch == 64) & (df.variant == name)].iloc[0]
        md.append(f"| {name} | {int(r64.stat_model_calls)} | " + " | ".join(cells) + f" | {r64.peak_mem_gib:.2f} |")
    md.append("")


# ----------------------------------------------------------------------------
# E7: validation against Fast-dLLM (LLaDA-8B, A100, B=1)
# ----------------------------------------------------------------------------
LLADA = dict(model_overrides=dict(intermediate_size=12288, vocab_size=126464),
             attention_overrides=dict(attention_type="mha", kv_heads=32))
FASTDLLM = {256: 3.2, 512: 3.3}  # Fast-dLLM Table 1, GSM8K 5-shot: +Cache throughput speedup over LLaDA


def exp_validation(n_jobs, md):
    print("[E7] validation vs Fast-dLLM (+Cache speedup, LLaDA-8B, A100, B=1)")
    b = 32  # Fast-dLLM default cache block size
    jobs = []
    for S in (400, 800, 1200):
        for O in (256, 512):
            full = S + O
            # LLaDA baseline: every step recomputes the whole canvas
            jobs.append(call_job("val_full", B=1, q=full, ctx=full, S=S, O=O, **LLADA))
            # Fast-dLLM PrefixCache: per block one refresh pass over the canvas, then b-1
            # steps over block + suffix (q = O - k*b) attending prefix cache + themselves
            for k in range(O // b):
                q = O - k * b
                jobs.append(call_job("val_suffix", B=1, q=q, ctx=full, S=S, O=O, k=k, **LLADA))
    df = run_all(jobs, n_jobs)
    save(df, "e7_validation_calls.csv")

    rows = []
    for S in (400, 800, 1200):
        for O in (256, 512):
            t_full = df[(df.tag == "val_full") & (df.S == S) & (df.O == O)].call_time.iloc[0]
            base = O * t_full  # 1 token per step, O steps
            suf = df[(df.tag == "val_suffix") & (df.S == S) & (df.O == O)]
            cache = (O // b) * t_full + (b - 1) * suf.call_time.sum()
            rows.append(dict(S=S, O=O, base_tok_s=O / base, cache_tok_s=O / cache, model_speedup=base / cache,
                             paper_speedup=FASTDLLM[O]))
    v = pd.DataFrame(rows)
    save(v, "e7_validation_summary.csv")
    md.append("## E7. Validation vs Fast-dLLM (Wu et al., ICLR 2026), Table 1: LLaDA-8B, A100, batch 1, GSM8K 5-shot\n")
    md.append("Published: LLaDA 6.7 tok/s -> +Cache 21.2 tok/s (3.2x) at gen 256; 3.2 -> 10.4 tok/s (3.3x) at gen 512.\n")
    md.append("| prompt S (assumed) | gen O | model LLaDA tok/s | model +Cache tok/s | model speedup | paper speedup |")
    md.append("|---|---|---|---|---|---|")
    for r in rows:
        md.append(f"| {r['S']} | {r['O']} | {r['base_tok_s']:.1f} | {r['cache_tok_s']:.1f} | "
                  f"{r['model_speedup']:.2f}x | {r['paper_speedup']:.1f}x |")
    md.append("")

    import matplotlib.pyplot as plt
    import numpy as np

    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    xs = np.arange(2)
    w = 0.2
    for i, S in enumerate((400, 800, 1200)):
        vals = [v[(v.S == S) & (v.O == O)].model_speedup.iloc[0] for O in (256, 512)]
        ax.bar(xs + (i - 1.5) * (w + 0.02), vals, w, color=C[i], label=f"RAPID model, S={S}")
    ax.bar(xs + 1.5 * (w + 0.02), [FASTDLLM[256], FASTDLLM[512]], w, color=AR_COLOR, label="Fast-dLLM measured")
    ax.set_xticks(xs, ["gen 256", "gen 512"])
    style(ax, title="Validation: KV-cache speedup for LLaDA-8B (A100, B=1)", ylabel="+Cache throughput / no-cache")
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper left")
    ax.set_ylim(0, max(v.model_speedup.max(), 3.3) * 1.35)
    fig.tight_layout()
    savefig(fig, "e7_validation.png")
    plt.close(fig)


EXPERIMENTS = {
    "checks": exp_checks,
    "eval": exp_eval,
    "callq": exp_call_cost,
    "br": exp_br_sweep,
    "batch": exp_batch,
    "prompt": exp_prompt,
    "ablation": exp_ablation,
    "validation": exp_validation,
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--only", default="", help="comma list of: " + ",".join(EXPERIMENTS))
    args = ap.parse_args()
    import matplotlib

    matplotlib.use("Agg")
    selected = [s for s in args.only.split(",") if s] or list(EXPERIMENTS)
    md = ["# Project 3: block diffusion in RAPID-LLM - result tables\n",
          "Generated by `python submission/reproduce.py`. Hardware: one A100 80 GB "
          "(configs/hardware-config/course_project/a100_80GB_1gpu.yaml) unless noted. Model: Llama-3.1-8B (BF16).\n"]
    t0 = time.time()
    sections = os.path.join(RESULTS, "sections")
    os.makedirs(sections, exist_ok=True)
    for name in selected:
        part = []
        EXPERIMENTS[name](args.jobs, part)
        with open(os.path.join(sections, f"{name}.md"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(part) + "\n")
    # summary.md = header + every experiment section that exists, in a fixed order
    for name in EXPERIMENTS:
        path = os.path.join(sections, f"{name}.md")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as fh:
                md.append(fh.read())
    out = os.path.join(RESULTS, "summary.md")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(md) + "\n")
    print(f"done in {time.time() - t0:.0f}s; tables in {os.path.relpath(out, REPO)}")


if __name__ == "__main__":
    main()
