# ECE201C Project 3: Block-Diffusion LLM in RAPID-LLM

This project adds a **block-diffusion decode schedule** (BD3-LM / Fast-dLLM style) to RAPID-LLM. It compares the
schedule with normal autoregressive (AR) decode for Llama-3.1-8B on one A100 80 GB. A block-diffusion model
writes its output in blocks of `b` positions. Each block is refined over `R` model calls, and every call
processes all `b` positions at once while reading the KV cache of the earlier text. An optional extra call then
writes the block's final K/V.

Everything in this folder is reproduced by one command (see [One-shot reproduction](#3-one-shot-reproduction)).

```
submission/
├── README.md                     this file
├── reproduce.py                  one-shot script: runs every experiment, writes results/ and plots/
├── scripts/
│   ├── rapid_runner.py           helpers: build a model YAML, run RAPID-LLM, price one call
│   └── build_slides.py           builds a generated draft from results/ and plots/
├── results/                      CSV files + summary.md (all tables quoted in the slides)
├── plots/                        PNG figures used in the slides
├── slides/remade/Project3_BlockDiffusion_UCLA_v4.pptx
├── slides/remade/Project3_BlockDiffusion_UCLA_v4.pdf
└── rapid_llm_project3.patch      every change to RAPID-LLM source, as a diff against the course branch
```

## 1. Setup

The setup was tested on macOS with Python 3.12. RAPID-LLM's pinned `numpy==2.3.3` needs Python 3.11 or later.

```bash
git clone -b course git@github.com:FrankC03/Rapid-LLM.git
cd Rapid-LLM

python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt pytest matplotlib python-pptx
pytest -q                     # 41 passed, 2 skipped (includes tests/test_block_diffusion.py)
```

For an independent patch check against the untouched course branch, clone
`https://github.com/gkarfakis19/Rapid-LLM.git`, check out `course`, copy
`submission/rapid_llm_project3.patch` into that clone, and run `git apply rapid_llm_project3.patch`.

`matplotlib` draws the figures and `python-pptx` builds the slides. RAPID-LLM itself needs only `requirements.txt`.

## 2. Running a single config

Block diffusion is switched on from the model YAML only, through a `project_param` block (course helper H1).
The hardware configs are unchanged. A ready config is included:

```bash
python run_perf.py --hardware_config configs/hardware-config/course_project/a100_80GB_1gpu.yaml \
                   --model_config configs/model-config/course_project/Llama3.1-8B_diffusion_inf.yaml
```

```yaml
project_param:
  diffusion: true                 # false or absent = normal AR decode (numbers identical to the course branch)
  block_size: 8                   # b: positions refined together; q = b tokens per call
  rounds_per_block: 4             # R: refinement calls per block
  commit_pass: true               # +1 call per block that writes the block's final K/V
  commit_pass_output_head: false  # the commit call needs no logits, so the LM head is skipped
  kv_cache: true                  # false = LLaDA-style: every call recomputes prompt + all O positions
```

Running without `project_param` gives exactly the original RAPID-LLM numbers. On screen, a diffusion run prints
the blocks, the model calls, the position-passes, the refine and commit call times, the decode FLOPs and the
peak memory, for example:

```
[diffusion] O=256, b=8, R=4, commit_pass=True, kv_cache=True: blocks=32, model calls=160, position-passes=1280
[diffusion] block 0: refine call=0.01617s, commit call=0.01557s, block=0.08024s; last block: 0.08223s
Decode mode: block_diffusion, model calls: 160, position-passes: 1280, decode FLOPs: 3.100e+14, peak memory: 17.91 GiB
```

`output/LLM/LLM_inference_results.txt` contains the same metrics.

## 3. One-shot reproduction

From the repository root, with the virtual environment active:

```bash
python submission/reproduce.py            # about 13 minutes on 8 cores (uses cpu_count-1 workers)
python submission/scripts/build_slides.py  # optional: build a draft without overwriting the final deck
```

Options: `--jobs N` sets the number of worker processes. `--only checks,eval` runs a subset, from
`checks, eval, callq, br, batch, prompt, ablation, validation`. A subset re-writes only its own section and reassembles `results/summary.md`.

Every run is analytical. No GPU is needed, and the results are deterministic.

## 4. Which output backs which slide

Slide numbers refer to `slides/remade/Project3_BlockDiffusion_UCLA_v4.pptx`; the matching PDF is in the same
directory. Slide 1 is the title, and slides 2–11 are the 10 content slides.

| Slide | What it shows | Experiment (`--only`) | Files |
|---|---|---|---|
| 2: Concept | block schedule, calls per token | (analytic) | – |
| 3: Why the hardware cares | cost of one call vs rows B·q (roofline knee) | `callq` | `plots/e2_call_cost_vs_rows.png`, `results/e2_call_cost_vs_q.csv`, summary §E2 |
| 4–5: Modeling | code changes, GEMM shapes, schedule | – | `rapid_llm_project3.patch` |
| 6: Checks | q = 1 reproduces AR exactly; README numbers unchanged | `checks` | `results/e0_checks.csv`, summary §E0 |
| 7: Validation | KV-cache speedup vs Fast-dLLM Table 1 (LLaDA-8B, A100) | `validation` | `plots/e7_validation.png`, `results/e7_validation_*.csv`, summary §E7 |
| 8: Required evaluation | B = 1/16/64, S = 512, O = 128/256, b = 8, R = 4 | `eval` | `results/e1_required_eval.csv`, `plots/e1_required_eval.png`, summary §E1 |
| 9: (b, R) ablation | decode speedup heat map | `br` | `plots/e3_bR_heatmap.png`, `results/e3_bR_sweep.csv`, summary §E3 |
| 10: Where AR catches up | batch sweep, A100 vs H100 crossover | `batch` | `plots/e4_batch_crossover.png`, `results/e4_batch_sweep.csv`, summary §E4 |
| 11: Long prompts + schedule ablations | S = 2K/8K/32K/128K; commit pass and no-cache ablations | `prompt`, `ablation` | `plots/e5_prompt_length.png`, `results/e5_*.csv`, `results/e6_*.csv`, summary §E5–E6 |

`results/summary.md` contains all the tables in one file. `results/reproduce_log.txt` is the console log of the
run used for the slides.

The long-prompt experiment (E5) runs the decode phase only: decode time plus the decode-phase peak memory, from
`calc_decode_peak_gb`. RAPID-LLM prices each prefill GEMM tile by tile. That takes about a minute at B·S = 64K
rows and would take hours at 64 × 32K, and the long-prompt question is about decode.

## 5. What was changed in RAPID-LLM

The full diff is in `rapid_llm_project3.patch`.

| File | Change |
|---|---|
| `llm_util.py` | `autoregressive_decoder_gemm`: every literal `1` became `q = query_tokens` (helper H2). QKV, output projection, FFN and the LM head get `M = B·q` rows over the same weights. Attention is a `q × ctx` rectangle per KV head group, which is exact for bidirectional attention inside a block. |
| `inference_timing.py` | `output_seq_len = query_tokens` (layer norms, residuals, SwiGLU, LM head). New `include_output_head` switch (the commit call skips the LM head). The decode memory peak uses `q` positions and is split out into `calc_decode_peak_gb`. Diffusion stats, TTFT and tokens/s are reported. The engine is exposed for single-call pricing. |
| `simulate_inference_graph.py` | `parse_diffusion_settings` reads `project_param`. `DecodeGraph._build_diffusion_decode_graph` builds the block schedule, prices sampled blocks and integrates them with the same trapezoid rule as AR. `_analytic_call_cost` reports FLOPs and HBM bytes. |
| `run_perf.py` | Prints and writes mode, model calls, position-passes, decode FLOPs and peak memory. |
| `configs/.../Llama3.1-8B_diffusion_inf.yaml` | The evaluation config (B = 16, S = 512, O = 256, b = 8, R = 4). |
| `tests/test_block_diffusion.py` | Unit tests for q-token shapes, settings parsing and the integration rule. |

## 6. Modeling assumptions (short form)

- **Fixed schedule.** The model always runs `R` rounds per block. The confidence-threshold early exit of
  Fast-dLLM is not modeled, and text quality is not modeled.
- **Block call.** `q = b` positions per sequence attend to the cached prefix plus the block itself
  (`ctx = S + k·b + b` for block k). The weights and the prefix KV are read once per call.
- **Commit pass.** The commit call (default on) has the same shape as a refine call but no LM head. It writes the
  block's final K/V. The `commit_pass: false` ablation models Fast-dLLM-style reuse of the K/V from the last round.
- **TTFT.** For diffusion, TTFT is prefill plus the `R` refine calls of block 0, because the first tokens are
  final after R rounds. For AR, it is prefill plus one decode step.
- **Sampling.** As for AR, only some blocks are priced (the first, the last, and every `sample_every`-th). The
  others come from a linear fit in context length.
- **Decode attention.** As in RAPID, decode attention is unfused: the `q·g × ctx` score matrix goes through
  memory. This penalizes large blocks (b ≥ 32) and very long contexts. A FlashDecoding-style kernel would be
  cheaper, so the long-context gains here are conservative.
- **Peak memory.** Diffusion keeps the same KV cache as AR, and its block activations grow with `B·b` rows, not
  `B·S`. The reported peak is the larger of prefill and decode, which for these settings is set by prefill.
  `decode_peak_gib` in the CSVs shows the decode-phase peak alone.
