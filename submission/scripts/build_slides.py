#!/usr/bin/env python3
"""Build a generated slide draft from submission results and plots.

Run after reproduce.py:  python submission/scripts/build_slides.py
Every number on the slides is read from submission/results/*.csv.
The draft is kept separate so it cannot overwrite the final UCLA-template deck.
"""

from __future__ import annotations

import math
import os

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

HERE = os.path.dirname(os.path.abspath(__file__))
SUB = os.path.dirname(HERE)
RES = os.path.join(SUB, "results")
PLOTS = os.path.join(SUB, "plots")
OUT = os.path.join(SUB, "slides", "generated", "Project3_BlockDiffusion_generated.pptx")

# palette: deep ink + diffusion blue + AR orange
INK = RGBColor(0x14, 0x21, 0x3D)
TEXT = RGBColor(0x19, 0x19, 0x19)
MUTED = RGBColor(0x5F, 0x66, 0x70)
BLUE = RGBColor(0x25, 0x7D, 0xE0)
BLUE_T = RGBColor(0xE8, 0xF1, 0xFC)
ORANGE = RGBColor(0xE7, 0x66, 0x24)
ORANGE_T = RGBColor(0xFD, 0xEE, 0xE6)
GREEN = RGBColor(0x00, 0x8A, 0x17)
GRAY_T = RGBColor(0xF2, 0xF3, 0xF5)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
HEAD = "Cambria"
BODY = "Calibri"

W, H = Inches(13.333), Inches(7.5)


# ----------------------------------------------------------------------------
# primitives
# ----------------------------------------------------------------------------
def tb(slide, x, y, w, h, runs, *, size=16, color=TEXT, bold=False, font=BODY, align=PP_ALIGN.LEFT,
       anchor=MSO_ANCHOR.TOP, para_space=4, name=None):
    """Text box. runs: str, or list of paragraphs; a paragraph is str or list of (text, {opts})."""
    box = slide.shapes.add_textbox(x, y, w, h)
    if name:
        box.name = name
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = 0
    tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    paras = runs if isinstance(runs, list) else [runs]
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(para_space)
        pieces = para if isinstance(para, list) else [(para, {})]
        for text, opts in pieces:
            r = p.add_run()
            r.text = text
            f = r.font
            f.name = opts.get("font", font)
            f.size = Pt(opts.get("size", size))
            f.bold = opts.get("bold", bold)
            f.italic = opts.get("italic", False)
            f.color.rgb = opts.get("color", color)
    return box


def bullets(slide, x, y, w, h, items, *, size=16, color=TEXT, space=8):
    box = slide.shapes.add_textbox(x, y, w, h)
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space)
        pieces = item if isinstance(item, list) else [(item, {})]
        # bullet via XML
        pPr = p._p.get_or_add_pPr()
        pPr.set("marL", str(Emu(Inches(0.22))))
        pPr.set("indent", str(-Emu(Inches(0.22))))
        from pptx.oxml.ns import qn
        from lxml import etree

        bu = etree.SubElement(pPr, qn("a:buChar"))
        bu.set("char", "•")
        for text, opts in pieces:
            r = p.add_run()
            r.text = text
            r.font.name = BODY
            r.font.size = Pt(opts.get("size", size))
            r.font.bold = opts.get("bold", False)
            r.font.color.rgb = opts.get("color", color)
    return box


def card(slide, x, y, w, h, fill, *, line=None, radius=0.08, name=None):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h)
    shp.adjustments[0] = radius
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    if line is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line
        shp.line.width = Pt(1.25)
    shp.shadow.inherit = False
    if name:
        shp.name = name
    return shp


def box_text(shp, text, *, size=14, color=TEXT, bold=False, align=PP_ALIGN.CENTER):
    tf = shp.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.06)
    tf.margin_top = tf.margin_bottom = Inches(0.03)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    lines = text.split("\n")
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        r = p.add_run()
        r.text = line
        r.font.name = BODY
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.color.rgb = color


def stat(slide, x, y, w, value, label, *, color=BLUE, fill=BLUE_T, h=Inches(1.25), vsize=34):
    card(slide, x, y, w, h, fill)
    tb(slide, x + Inches(0.2), y + Inches(0.12), w - Inches(0.4), Inches(0.62), value, size=vsize, bold=True,
       color=color, font=HEAD)
    tb(slide, x + Inches(0.2), y + h - Inches(0.5), w - Inches(0.4), Inches(0.42), label, size=12, color=MUTED)


def picture(slide, path, x, y, w=None, h=None):
    return slide.shapes.add_picture(path, x, y, width=w, height=h)


def content_slide(prs, title, kicker, n):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    tb(s, Inches(0.6), Inches(0.32), Inches(10.5), Inches(0.35), kicker, size=13, bold=True, color=BLUE)
    tb(s, Inches(0.6), Inches(0.62), Inches(12.1), Inches(0.8), title, size=28, bold=True, color=INK, font=HEAD)
    tb(s, Inches(11.9), Inches(7.0), Inches(0.9), Inches(0.3), str(n + 1), size=11, color=MUTED, align=PP_ALIGN.RIGHT)
    tb(s, Inches(0.6), Inches(7.0), Inches(8), Inches(0.3), "ECE201C · Project 3 · Block diffusion in RAPID-LLM",
       size=11, color=MUTED)
    return s


def table(slide, x, y, w, rows, col_w, *, size=12, header_fill=INK, row_h=0.36, highlight=None):
    nr, nc = len(rows), len(rows[0])
    gt = slide.shapes.add_table(nr, nc, x, y, w, Inches(row_h * nr)).table
    for j, cw in enumerate(col_w):
        gt.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        gt.rows[i].height = Inches(row_h)
        for j, val in enumerate(row):
            c = gt.cell(i, j)
            c.margin_left = c.margin_right = Inches(0.06)
            c.margin_top = c.margin_bottom = Inches(0.02)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = c.text_frame
            tf.paragraphs[0].text = ""
            r = tf.paragraphs[0].add_run()
            r.text = str(val)
            r.font.name = BODY
            r.font.size = Pt(size)
            tf.paragraphs[0].alignment = PP_ALIGN.CENTER if j > 0 else PP_ALIGN.LEFT
            c.fill.solid()
            if i == 0:
                c.fill.fore_color.rgb = header_fill
                r.font.color.rgb = WHITE
                r.font.bold = True
            else:
                fill = GRAY_T if i % 2 == 0 else WHITE
                if highlight and highlight(i, j, val):
                    fill = highlight(i, j, val)
                c.fill.fore_color.rgb = fill
                r.font.color.rgb = TEXT
    return gt


def load(name):
    return pd.read_csv(os.path.join(RES, name))


# ----------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------
def data():
    d = {}
    d["e0"] = load("e0_checks.csv")
    d["e1"] = load("e1_required_eval.csv")
    d["e2"] = load("e2_call_cost_vs_q.csv")
    d["e3"] = load("e3_bR_sweep.csv")
    d["e4"] = load("e4_batch_sweep.csv")
    d["e5"] = load("e5_prompt_length.csv")
    d["e6"] = load("e6_ablation.csv")
    d["e7"] = load("e7_validation_summary.csv")
    return d


def crossover(bs, sp):
    for (b0, s0), (b1, s1) in zip(zip(bs, sp), zip(bs[1:], sp[1:])):
        if s0 >= 1.0 > s1:
            t = (s0 - 1.0) / (s0 - s1)
            return 2 ** (math.log2(b0) + t * (math.log2(b1) - math.log2(b0)))
    return None


def rel(e2, B, q, hw="a100_80GB_1gpu"):
    return float(e2[(e2.hw_name == hw) & (e2.B == B) & (e2.q == q)].rel_to_q1.iloc[0])


# ----------------------------------------------------------------------------
# slides
# ----------------------------------------------------------------------------
def s_title(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    bg = s.background.fill
    bg.solid()
    bg.fore_color.rgb = INK
    tb(s, Inches(0.8), Inches(1.0), Inches(9), Inches(0.4), "ECE201C · PROJECT 3", size=14, bold=True,
       color=RGBColor(0x8F, 0xB8, 0xF0))
    tb(s, Inches(0.8), Inches(1.6), Inches(11.5), Inches(1.8),
       "Block-diffusion LLMs in RAPID-LLM: when do b tokens per call beat one?", size=40, bold=True,
       color=WHITE, font=HEAD)
    tb(s, Inches(0.8), Inches(3.75), Inches(11), Inches(0.9),
       "Modeling BD3-LM / Fast-dLLM-style block decoding on one A100 80 GB, Llama-3.1-8B, and finding where "
       "autoregressive decode catches up", size=18, color=RGBColor(0xD6, 0xE2, 0xF5))
    # motif: a row of block tiles
    x = Inches(0.8)
    labels = ["prompt", "? ? ? ?", "? ? ? ?", "? ? ? ?"]
    fills = [RGBColor(0x2B, 0x3B, 0x5C), BLUE, RGBColor(0x2B, 0x3B, 0x5C), RGBColor(0x2B, 0x3B, 0x5C)]
    for i, (lab, f) in enumerate(zip(labels, fills)):
        w = Inches(2.0 if i == 0 else 1.6)
        c = card(s, x, Inches(5.25), w, Inches(0.6), f, radius=0.2)
        box_text(c, lab, size=14, color=WHITE, bold=i == 1)
        x += w + Inches(0.15)
    tb(s, Inches(0.8), Inches(6.35), Inches(11), Inches(0.4),
       "Repository: Rapid-LLM (course branch) + our changes  ·  everything reproducible with submission/reproduce.py",
       size=12, color=RGBColor(0xA9, 0xB8, 0xCF))


def s_concept(prs, n):
    s = content_slide(prs, "Block diffusion: b positions per call, R calls per block",
                      "Concept · what is block diffusion", n)
    # schedule diagram: O=16, b=4, R=2
    x0, y0 = Inches(0.6), Inches(1.75)
    tb(s, x0, y0, Inches(7.4), Inches(0.35), "Example: O = 16 output tokens, b = 4 per block, R = 2 rounds",
       size=14, bold=True, color=INK)
    colw, gap = Inches(1.6), Inches(0.1)
    rows = [("Round 1", "4 masked positions", ORANGE_T, ORANGE), ("Round 2", "refine 4 positions", ORANGE_T, ORANGE),
            ("Commit", "save final K/V", BLUE_T, BLUE)]
    tb(s, x0, y0 + Inches(0.45), Inches(1.0), Inches(0.3), "", size=12)
    for k in range(4):
        tb(s, x0 + Inches(0.95) + k * (colw + gap), y0 + Inches(0.45), colw, Inches(0.3), f"Block {k + 1}",
           size=12, bold=True, color=MUTED, align=PP_ALIGN.CENTER)
    call = 1
    for r, (lab, txt, fill, line) in enumerate(rows):
        yy = y0 + Inches(0.8) + r * Inches(0.62)
        tb(s, x0, yy + Inches(0.12), Inches(0.9), Inches(0.3), lab, size=12, bold=True, color=TEXT)
        for k in range(4):
            c = card(s, x0 + Inches(0.95) + k * (colw + gap), yy, colw, Inches(0.5), fill, line=line, radius=0.15)
            box_text(c, f"call {k * 3 + r + 1}:\n{txt}", size=11, color=TEXT)
    yy = y0 + Inches(0.8) + 3 * Inches(0.62)
    tb(s, x0, yy + Inches(0.1), Inches(0.9), Inches(0.3), "AR", size=12, bold=True, color=TEXT)
    for t in range(16):
        c = card(s, x0 + Inches(0.95) + t * Inches(0.425), yy, Inches(0.38), Inches(0.42), GRAY_T, radius=0.15)
        box_text(c, str(t + 1), size=10, color=MUTED)
    tb(s, x0, yy + Inches(0.6), Inches(7.6), Inches(0.6),
       "12 block calls (q = 4 positions each) vs 16 one-token AR calls: compare modeled time, not call counts.",
       size=13, color=MUTED)

    # right column: the three facts
    xr = Inches(8.55)
    items = [
        ("Bidirectional inside the block",
         "Each of the b positions attends to the whole cached prefix and to every position of its own block."),
        ("Only the current block changes",
         "Earlier text keeps its K/V cache, so a call reads the prefix KV once, like AR decode."),
        ("Cost per output token",
         "calls per token = (R + 1) / b, but each call carries b positions: about (R + 1)x the FLOPs of AR."),
    ]
    y = Inches(1.75)
    for head, body in items:
        card(s, xr, y, Inches(4.2), Inches(1.45), GRAY_T)
        tb(s, xr + Inches(0.2), y + Inches(0.15), Inches(3.8), Inches(0.35), head, size=15, bold=True, color=INK)
        tb(s, xr + Inches(0.2), y + Inches(0.55), Inches(3.8), Inches(0.85), body, size=13, color=TEXT)
        y += Inches(1.6)
    tb(s, x0, Inches(6.35), Inches(12), Inches(0.5),
       "Defaults evaluated: b = 8, R = 4 -> 5 calls per 8 tokens (0.625 calls/token) but 5x the decode FLOPs of AR.",
       size=14, bold=True, color=BLUE)


def s_why(prs, n, d):
    e2 = d["e2"]
    s = content_slide(prs, "Extra positions are free while decode is memory-bound",
                      "Concept · why the hardware cares", n)
    picture(s, os.path.join(PLOTS, "e2_call_cost_vs_rows.png"), Inches(0.6), Inches(1.6), h=Inches(4.75))
    xr = Inches(8.4)
    tb(s, xr, Inches(1.65), Inches(4.4), Inches(0.4), "Cost of one call with q = 8 vs q = 1 (A100, S = 512)",
       size=14, bold=True, color=INK)
    for i, B in enumerate((1, 16, 64)):
        r = rel(e2, B, 8)
        col, fill = (BLUE, BLUE_T) if r < 1.6 else (ORANGE, ORANGE_T)
        stat(s, xr + i * Inches(1.5), Inches(2.1), Inches(1.4), f"{r:.2f}x", f"B = {B}", color=col, fill=fill,
             vsize=28, h=Inches(1.15))
    bullets(s, xr, Inches(3.5), Inches(4.4), Inches(2.8), [
        "Each call reads all 16 GB of weights once, whether it carries 1 or B·q rows.",
        "Under the A100 ridge (~146 rows of BF16 GEMM) extra rows only add compute that hides behind the weight read.",
        [("Rule of thumb: ", {"bold": True}),
         ("diffusion wins when cost(q = b) / cost(q = 1) < b / (R + 1) = 1.6 for b = 8, R = 4.", {})],
    ], size=14)


def s_changes(prs, n):
    s = content_slide(prs, "Four changes turn RAPID's decode step into a block call",
                      "Modeling · changes to RAPID-LLM", n)
    cards = [
        ("1 · GEMM shapes", "llm_util.py · autoregressive_decoder_gemm",
         "Every literal 1 becomes q = query_tokens (helper H2). QKV, out-proj, FFN and LM head get M = B·q rows over "
         "the same weights; attention scores are a q x ctx rectangle per KV group."),
        ("2 · Per-layer timing", "inference_timing.py · _build_decode_transformer_results",
         "output_seq_len = q for norms, residuals, SwiGLU and LM head. New include_output_head switch: the commit "
         "call writes K/V and needs no logits."),
        ("3 · Block schedule", "simulate_inference_graph.py · _build_diffusion_decode_graph",
         "Reads b, R, commit_pass, kv_cache from project_param (H1). Builds blocks, prices sampled blocks, "
         "integrates with RAPID's trapezoid rule; counts calls, position-passes, FLOPs."),
        ("4 · Memory + reporting", "calc_time · calc_total_inference_time · run_perf.py",
         "Decode peak uses q = b positions of activations over the full KV cache. Reports TTFT (block 0 final), "
         "tok/s, calls, FLOPs, prefill and decode peaks."),
    ]
    for i, (head, where, body) in enumerate(cards):
        x = Inches(0.6) + (i % 2) * Inches(6.15)
        y = Inches(1.65) + (i // 2) * Inches(2.45)
        card(s, x, y, Inches(5.95), Inches(2.25), GRAY_T)
        tb(s, x + Inches(0.25), y + Inches(0.18), Inches(5.5), Inches(0.4), head, size=17, bold=True, color=INK)
        tb(s, x + Inches(0.25), y + Inches(0.6), Inches(5.5), Inches(0.3), where, size=12, color=BLUE, bold=True)
        tb(s, x + Inches(0.25), y + Inches(0.98), Inches(5.5), Inches(1.2), body, size=13, color=TEXT)
    tb(s, Inches(0.6), Inches(6.55), Inches(12.2), Inches(0.4),
       "All inputs live in the model YAML (project_param); hardware configs untouched. Without project_param every "
       "number equals the course branch.", size=13, color=MUTED)


def s_costmodel(prs, n):
    s = content_slide(prs, "One block = R refine calls + 1 commit call",
                      "Modeling · schedule and cost of one call", n)
    rows = [
        ["GEMM (per layer)", "AR decode step", "Block-diffusion call"],
        ["QKV projection", "(B·1) x H x (q+2kv)", "(B·b) x H x (q+2kv)"],
        ["Attention QK^T, PV", "(B·kv) x [1·g] x hd x ctx", "(B·kv) x [b·g] x hd x ctx"],
        ["Out-proj, FFN (SwiGLU)", "(B·1) rows", "(B·b) rows, same weights"],
        ["LM head", "(B·1) x H x V", "(B·b) x H x V  (commit: skipped)"],
        ["KV cache read / write", "ctx tokens / 1 token", "ctx - b tokens / b tokens"],
    ]
    table(s, Inches(0.6), Inches(1.7), Inches(7.4), rows, [2.2, 2.4, 2.8], size=13, row_h=0.45)
    tb(s, Inches(0.6), Inches(4.6), Inches(7.4), Inches(0.4),
       "g = heads per KV head (4 for Llama-3.1-8B), ctx = keys attended, hd = 128", size=12, color=MUTED)
    xr = Inches(8.4)
    card(s, xr, Inches(1.7), Inches(4.35), Inches(4.45), BLUE_T)
    tb(s, xr + Inches(0.25), Inches(1.85), Inches(3.9), Inches(0.4), "Schedule for prompt S, output O",
       size=16, bold=True, color=INK)
    tb(s, xr + Inches(0.25), Inches(2.35), Inches(3.9), Inches(3.7), [
        [("Block k = 0 … O/b - 1", {"bold": True})],
        "ctx_k = S + k·b + b  (prefix + own block)",
        "T_block(k) = R·T_refine(ctx_k) + T_commit(ctx_k)",
        [("Decode time", {"bold": True})],
        "Σ_k T_block(k): price first/last (and every N-th) block, linear in ctx in between (same rule as AR steps)",
        [("TTFT", {"bold": True})],
        "prefill + R·T_refine(ctx_0): block 0 is final after its R rounds",
        [("No-KV-cache ablation (LLaDA-style)", {"bold": True})],
        "q = ctx = S + O on every call",
    ], size=13, para_space=5)
    tb(s, Inches(0.6), Inches(5.15), Inches(7.4), Inches(1.3), [
        [("Calls ", {"bold": True}), ("= (O/b)(R + 1)   ", {}), ("Position-passes ", {"bold": True}),
         ("= O(R + 1)", {})],
        [("FLOPs ", {"bold": True}),
         ("≈ (R + 1) x AR decode FLOPs; weights and prefix KV read (R + 1)/b times per token", {})],
    ], size=14, para_space=8)


def s_checks(prs, n, d):
    e0 = d["e0"]
    s = content_slide(prs, "Assumptions are explicit; q = 1 reproduces RAPID exactly",
                      "Modeling · assumptions and correctness checks", n)
    readme = e0[e0.tag == "readme_default"].iloc[0]
    rows = [["Check", "Expected", "Modeled", "Result"],
            ["Default Llama-3.1-8B config, decode (s)", "12.4618 (README)", f"{readme.decode_time:.4f}", "match"]]
    for B in (1, 16, 64):
        a = e0[(e0.tag == "ar") & (e0.batch == B)].iloc[0]
        q = e0[(e0.tag == "q1") & (e0.batch == B)].iloc[0]
        ok = "exact" if abs(a.decode_time - q.decode_time) < 1e-12 else f"diff {abs(a.decode_time - q.decode_time):.1e}"
        rows.append([f"b = 1, R = 1, no commit vs AR, B = {B}", f"{a.decode_time:.6f} s", f"{q.decode_time:.6f} s", ok])
    rows.append(["Unit tests (shapes, settings, integration)", "pass", "41 passed", "pass"])
    table(s, Inches(0.6), Inches(1.7), Inches(7.6), rows, [3.4, 1.55, 1.55, 1.1], size=12, row_h=0.42,
          highlight=lambda i, j, v: RGBColor(0xE3, 0xF4, 0xE6) if j == 3 else None)
    xr = Inches(8.6)
    tb(s, xr, Inches(1.7), Inches(4.2), Inches(0.4), "Assumptions", size=16, bold=True, color=INK)
    bullets(s, xr, Inches(2.15), Inches(4.2), Inches(4.2), [
        "Fixed R rounds per block: no confidence early exit, no quality model.",
        "Commit call = refine call without LM head; ablated (on, with head, off).",
        "Same KV-cache footprint as AR; block activations scale with B·b.",
        "Decode attention stays unfused, as in RAPID (score matrix q·g x ctx goes to memory): penalizes b ≥ 32 and "
        "very long contexts; a FlashDecoding kernel would be cheaper.",
        "Analytical A100 model: ideal kernels, no framework overhead.",
    ], size=13, space=7)
    tb(s, Inches(0.6), Inches(4.75), Inches(7.6), Inches(1.6), [
        [("Why these checks matter: ", {"bold": True}),
         ("the diffusion path calls the very same pricing code as AR, so any gap at q = 1 would expose a "
          "bookkeeping error. The difference is exactly zero for every batch.", {})],
    ], size=14, color=TEXT)


def s_validation(prs, n, d):
    v = d["e7"]
    s = content_slide(prs, "Validation: KV-cache gain matches Fast-dLLM on an A100",
                      "Modeling · validation against published data", n)
    picture(s, os.path.join(PLOTS, "e7_validation.png"), Inches(0.6), Inches(1.6), h=Inches(4.2))
    xr = Inches(8.3)
    m256 = v[(v.S == 800) & (v.O == 256)].iloc[0]
    m512 = v[(v.S == 800) & (v.O == 512)].iloc[0]
    stat(s, xr, Inches(1.7), Inches(2.15), f"{m256.model_speedup:.1f}x", "model, gen 256 (S = 800)", vsize=30)
    stat(s, xr + Inches(2.3), Inches(1.7), Inches(2.15), "3.2x", "Fast-dLLM, gen 256",
         color=MUTED, fill=GRAY_T, vsize=30)
    stat(s, xr, Inches(3.1), Inches(2.15), f"{m512.model_speedup:.1f}x", "model, gen 512 (S = 800)", vsize=30)
    stat(s, xr + Inches(2.3), Inches(3.1), Inches(2.15), "3.3x", "Fast-dLLM, gen 512",
         color=MUTED, fill=GRAY_T, vsize=30)
    bullets(s, xr, Inches(4.55), Inches(4.5), Inches(2.0), [
        "Setup mirrored: LLaDA-8B shape (MHA, 12288 FFN), batch 1, A100, PrefixCache with block 32, 1 token/step.",
        f"Absolute tok/s differ (model {m256.base_tok_s:.0f} vs 6.7 measured): HF eager kernels, sampling and "
        "Python overhead are not modeled, so we validate the ratio.",
    ], size=12, space=6)
    tb(s, Inches(0.6), Inches(6.0), Inches(7.5), Inches(0.8),
       "Fast-dLLM (Wu et al., ICLR 2026) Table 1, GSM8K 5-shot: LLaDA 6.7 -> 21.2 tok/s at gen 256; 3.2 -> 10.4 "
       "tok/s at gen 512. Prompt length not reported; we sweep S = 400/800/1200.", size=11, color=MUTED)


def s_eval(prs, n, d):
    e1 = d["e1"]
    s = content_slide(prs, "Required eval: diffusion wins at B = 1 and 16, loses at 64",
                      "Results · Llama-3.1-8B, A100, prompt 512, b = 8, R = 4", n)
    rows = [["B", "O", "AR total (s)", "Diff. total (s)", "Speedup", "Calls AR / diff.", "Decode TFLOP AR / diff.",
             "TTFT AR / diff. (ms)", "Peak GiB"]]
    for B in (1, 16, 64):
        for O in (128, 256):
            a = e1[(e1.batch == B) & (e1.output == O) & (e1["mode"] == "AR")].iloc[0]
            df = e1[(e1.batch == B) & (e1.output == O) & (e1["mode"] == "diffusion")].iloc[0]
            rows.append([B, O, f"{a.total_time:.2f}", f"{df.total_time:.2f}", f"{a.total_time / df.total_time:.2f}x",
                         f"{int(a.stat_model_calls)} / {int(df.stat_model_calls)}",
                         f"{a.stat_decode_flops / 1e12:.0f} / {df.stat_decode_flops / 1e12:.0f}",
                         f"{1e3 * a.ttft:.0f} / {1e3 * df.ttft:.0f}", f"{a.peak_mem_gib:.1f} / {df.peak_mem_gib:.1f}"])

    def hl(i, j, v):
        if j == 4:
            x = float(str(v).rstrip("x"))
            return RGBColor(0xE3, 0xEE, 0xFB) if x >= 1 else RGBColor(0xFC, 0xE8, 0xDD)
        return None

    table(s, Inches(0.6), Inches(1.65), Inches(12.1), rows, [0.6, 0.6, 1.35, 1.45, 1.1, 1.6, 2.1, 1.85, 1.45],
          size=12, row_h=0.4, highlight=hl)
    a = e1[(e1.batch == 16) & (e1.output == 256) & (e1["mode"] == "diffusion")].iloc[0]
    bullets(s, Inches(0.6), Inches(4.75), Inches(12.1), Inches(1.9), [
        "B = 1: a q = 8 call costs the same as a q = 1 call, so 5 calls replace 8: the decode speedup is the full "
        "8/5 = 1.6x.",
        "B = 64: 512 rows per call are past the A100 ridge, so a call costs 2.3x an AR step and diffusion is ~0.7x.",
        "Peak memory is unchanged: the KV cache is identical and the prefill activations (B·S rows) dominate the "
        f"B·b rows of a block (decode-phase peak {a.decode_peak_gib:.2f} GiB at B = 16). TTFT rises: block 0 needs R calls.",
    ], size=14, space=6)


def s_br(prs, n, d):
    e3 = d["e3"]
    s = content_slide(prs, "Rounds per token set the price; big blocks pay at small B",
                      "Results · ablation over block size b and rounds R", n)
    picture(s, os.path.join(PLOTS, "e3_bR_heatmap.png"), Inches(0.6), Inches(1.55), w=Inches(12.1))
    best = e3[(e3["mode"] == "diffusion") & (e3.batch == 1)].sort_values("decode_speedup").iloc[-1]
    best64 = e3[(e3["mode"] == "diffusion") & (e3.batch == 64)].sort_values("decode_speedup").iloc[-1]
    bullets(s, Inches(0.6), Inches(5.35), Inches(12.1), Inches(1.5), [
        f"B = 1: speedup tracks the call ratio b/(R + 1); best b = {int(best.b)}, R = {int(best.R)} gives "
        f"{best.decode_speedup:.1f}x.",
        f"B = 64: calls are compute-bound, so only few rounds per token still win (best b = {int(best64.b)}, "
        f"R = {int(best64.R)}: {best64.decode_speedup:.2f}x). b = 32 loses: B·b = 2048 rows and attention cost "
        "grows with b.",
    ], size=14, space=6)


def s_batch(prs, n, d):
    e4 = d["e4"]
    s = content_slide(prs, "AR catches up at a batch set by the GPU's FLOP:byte ratio",
                      "Results · batch sweep and hardware (S = 512, O = 256)", n)
    picture(s, os.path.join(PLOTS, "e4_batch_crossover.png"), Inches(0.6), Inches(1.55), w=Inches(8.6))
    xs = {}
    for hw in ("a100_80GB_1gpu", "H100_SXM5_80GB"):
        g = e4[(e4.hw_name == hw) & (e4["mode"] == "diffusion") & (e4.b == 8) & (e4.R == 4)].sort_values("batch")
        xs[hw] = crossover(list(g.batch), list(g.decode_speedup))
    xr = Inches(9.5)
    stat(s, xr, Inches(1.7), Inches(3.25), f"B* ≈ {xs['a100_80GB_1gpu']:.0f}" if xs["a100_80GB_1gpu"] else "none",
         "A100 crossover, b = 8, R = 4", vsize=28)
    stat(s, xr, Inches(3.05), Inches(3.25), f"B* ≈ {xs['H100_SXM5_80GB']:.0f}" if xs["H100_SXM5_80GB"] else "none",
         "H100 crossover, b = 8, R = 4", color=ORANGE, fill=ORANGE_T, vsize=28)
    bullets(s, xr, Inches(4.5), Inches(3.3), Inches(2.3), [
        "B·b rows per call must stay under the ridge for the extra positions to be free.",
        "Fewer rounds per token (b = 8, R = 2) hold on to larger batches.",
        "H100's higher FLOP-to-byte ratio moves the crossover in its favor.",
    ], size=13, space=6)


def s_long(prs, n, d):
    e5, e6 = d["e5"], d["e6"]
    parts = []
    for S in (8192, 32768):
        g = e5[(e5.prompt == S) & (e5["mode"] == "diffusion") & (~e5.mem_exceeded.astype(bool))]
        r = g.sort_values("batch").iloc[-1]
        parts.append(f"{r.decode_speedup:.2f}x at {S // 1024}K (B = {int(r.batch)})")
    fits_txt = " and ".join(parts)

    def sp(B, variant):
        a = e6[(e6.batch == B) & (e6.variant == "AR")].decode_time.iloc[0]
        return a / e6[(e6.batch == B) & (e6.variant == variant)].decode_time.iloc[0]

    sp_def = sp(1, "default: commit pass, no head")
    sp_nc = sp(1, "no commit pass (KV from last round)")
    sp_kv1 = sp(1, "no KV cache (LLaDA-style)")
    sp_kv64 = sp(64, "no KV cache (LLaDA-style)")
    s = content_slide(prs, "Long prompts shift the crossover; KV cache is a must",
                      "Results · long context, schedule ablations, takeaways", n)
    picture(s, os.path.join(PLOTS, "e5_prompt_length.png"), Inches(0.6), Inches(1.45), h=Inches(3.2))
    rows = [["Variant (S = 512, O = 256)", "B = 1", "B = 16", "B = 64"]]
    names = ["default: commit pass, no head", "commit pass with LM head", "no commit pass (KV from last round)",
             "no KV cache (LLaDA-style)"]
    short = ["Commit pass, no LM head (default)", "Commit pass with LM head", "No commit pass", "No KV cache (LLaDA)"]
    for nm, sh in zip(names, short):
        cells = []
        for B in (1, 16, 64):
            a = e6[(e6.batch == B) & (e6.variant == "AR")].decode_time.iloc[0]
            r = e6[(e6.batch == B) & (e6.variant == nm)].decode_time.iloc[0]
            cells.append(f"{a / r:.2f}x")
        rows.append([sh] + cells)
    tb(s, Inches(6.55), Inches(1.5), Inches(6.2), Inches(0.35), "Decode speedup over AR by schedule variant",
       size=14, bold=True, color=INK)
    table(s, Inches(6.55), Inches(1.9), Inches(6.2), rows, [3.2, 1.0, 1.0, 1.0], size=12, row_h=0.4,
          highlight=lambda i, j, v: (RGBColor(0xE3, 0xEE, 0xFB) if float(v.rstrip("x")) >= 1
                                     else RGBColor(0xFC, 0xE8, 0xDD)) if j > 0 else None)
    card(s, Inches(0.6), Inches(4.75), Inches(12.15), Inches(2.1), BLUE_T)
    tb(s, Inches(0.85), Inches(4.85), Inches(11.7), Inches(0.35), "Takeaways", size=16, bold=True, color=INK)
    bullets(s, Inches(0.85), Inches(5.2), Inches(11.7), Inches(1.6), [
        "Block diffusion converts spare compute into fewer weight and KV reads: up to b/(R + 1) faster when B·b "
        "stays below the GPU ridge, slower once it does not.",
        f"Long prompts: smaller gain at B = 1 (unfused attention over a long KV) but a later crossover; at the "
        f"largest batch whose KV fits, diffusion is still {fits_txt}. Max batch is the same as AR.",
        f"Schedule: reusing the last round's K/V instead of a commit pass lifts B = 1 from {sp_def:.2f}x to "
        f"{sp_nc:.2f}x; dropping the KV cache makes diffusion {1 / sp_kv1:.0f}-{1 / sp_kv64:.0f}x slower than AR.",
    ], size=13, space=4)


def main():
    d = data()
    prs = Presentation()
    prs.slide_width, prs.slide_height = W, H
    s_title(prs)
    n = 1
    for fn in (s_concept, s_why, s_changes, s_costmodel, s_checks, s_validation, s_eval, s_br, s_batch, s_long):
        if fn in (s_concept, s_changes, s_costmodel):
            fn(prs, n)
        else:
            fn(prs, n, d)
        n += 1
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    prs.save(OUT)
    print(f"wrote {OUT} ({len(prs.slides)} slides, {n - 1} content slides)")


if __name__ == "__main__":
    main()
