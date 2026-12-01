"""Thin helpers to run RAPID-LLM (Project 3: block diffusion) from Python.

Every run happens in its own worker process with its own scratch working
directory, because RAPID-LLM writes intermediate files to ./output/LLM.
"""

from __future__ import annotations

import contextlib
import copy
import io
import os
import sys
import tempfile
from typing import Any, Dict, Optional

import yaml

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

HW_A100 = os.path.join(REPO, "configs/hardware-config/course_project/a100_80GB_1gpu.yaml")
HW_H100 = os.path.join(REPO, "configs/hardware-config/course_project/H100_SXM5_80GB.yaml")
LLAMA_8B = os.path.join(REPO, "configs/model-config/course_project/Llama3.1-8B_inf.yaml")


def make_model_dict(
    base_yaml: str = LLAMA_8B,
    *,
    batch: int,
    prompt: int,
    output: int,
    diffusion: Optional[Dict[str, Any]] = None,
    model_overrides: Optional[Dict[str, Any]] = None,
    attention_overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Model YAML as a dict: base model + batch / prompt / output + project_param."""
    with open(base_yaml, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    data = copy.deepcopy(data)
    mp = data["model_param"]
    mp["global_batch_size"] = int(batch)
    mp["seq_len"] = int(prompt) + int(output)
    mp["decode_len"] = int(output)
    for k, v in (model_overrides or {}).items():
        mp[k] = v
    for k, v in (attention_overrides or {}).items():
        mp["attention"][k] = v
    data.pop("project_param", None)
    if diffusion is not None:
        pp = {"diffusion": True}
        pp.update(diffusion)
        data["project_param"] = pp
    return data


def _load(hw_yaml: str, model_dict: Dict[str, Any], workdir: str):
    import config  # noqa: E402  (RAPID-LLM module)

    path = os.path.join(workdir, "model.yaml")
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(model_dict, fh, sort_keys=False)
    hw = config.parse_config(hw_yaml, config_type="hardware")
    model = config.parse_config(path, config_type="LLM")
    config.validate_configs(hw, model)
    return hw, model


@contextlib.contextmanager
def _sandbox():
    old = os.getcwd()
    with tempfile.TemporaryDirectory(prefix="rapid_p3_") as tmp:
        os.chdir(tmp)
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                yield tmp, buf
        finally:
            os.chdir(old)


def run_full(job: Dict[str, Any]) -> Dict[str, Any]:
    """Full prefill + decode run. job = {hw, model (dict), tag...}. Returns metrics."""
    from inference_timing import TimeCalculationLLMInference
    import util

    with _sandbox() as (tmp, buf):
        hw, model = _load(job["hw"], job["model"], tmp)
        tc = TimeCalculationLLMInference(hw, model, "LLM", output_dir=os.path.join(tmp, "output", "LLM"))
        res = tc.calc_total_inference_time()
        try:
            util.flush_log_queue()
        except Exception:
            pass
    stats = dict(res.get("decode_stats") or {})
    stats.pop("sampled_blocks", None)
    B = res["batch_size"]
    O = res["decode_len"]
    out = {
        "prefill_time": res["prefill_time"],
        "decode_time": res["decode_time"],
        "total_time": res["total_inference_time"],
        "ttft": res["time_to_first_token"],
        "peak_mem_gib": res.get("memory_peak_gb"),
        "prefill_peak_gib": res.get("prefill_peak_gb"),
        "decode_peak_gib": res.get("decode_peak_gb"),
        "mem_exceeded": res.get("memory_capacity_exceeded"),
        "batch": B,
        "prompt": res["prefill_len"],
        "output": O,
        "decode_tok_s": B * O / res["decode_time"] if res["decode_time"] > 0 else 0.0,
        "e2e_tok_s": B * O / res["total_inference_time"] if res["total_inference_time"] > 0 else 0.0,
        "ms_per_token": 1e3 * res["decode_time"] / O if O else 0.0,
    }
    out.update({f"stat_{k}": v for k, v in stats.items()})
    out.update({k: v for k, v in job.items() if k not in ("hw", "model")})
    return out


def price_call(job: Dict[str, Any]) -> Dict[str, Any]:
    """Time of ONE model call: q positions per sequence, attending to ctx keys.

    job = {hw, model (dict), q, ctx, head (bool), tag...}
    """
    from inference_timing import TimeCalculationLLMInference

    with _sandbox() as (tmp, buf):
        hw, model = _load(job["hw"], job["model"], tmp)
        tc = TimeCalculationLLMInference(hw, model, "LLM", output_dir=os.path.join(tmp, "output", "LLM"))
        graph = tc.make_inference_engine().make_decode_graph()
        t, _ = graph._price_call(
            label="call", query_tokens=int(job["q"]), context_len=int(job["ctx"]), output_head=bool(job.get("head", True))
        )
        flops, hbm = graph._analytic_call_cost(
            query_tokens=int(job["q"]), context_len=int(job["ctx"]), output_head=bool(job.get("head", True))
        )
    out = {"call_time": t, "call_flops": flops, "call_hbm_bytes": hbm}
    out.update({k: v for k, v in job.items() if k not in ("hw", "model")})
    return out


def run_decode(job: Dict[str, Any]) -> Dict[str, Any]:
    """Decode phase only (no prefill pricing): decode time, stats and the decode-phase
    peak memory. Used for long prompts, where RAPID's prefill GEMM pricing is slow."""
    from inference_timing import TimeCalculationLLMInference

    with _sandbox() as (tmp, buf):
        hw, model = _load(job["hw"], job["model"], tmp)
        tc = TimeCalculationLLMInference(hw, model, "LLM", output_dir=os.path.join(tmp, "output", "LLM"))
        graph = tc.make_inference_engine().make_decode_graph()
        decode_time, _, _ = graph.build_decode_graph()
        stats = dict(graph.decode_stats)
        tc2 = TimeCalculationLLMInference(hw, model, "LLM", output_dir=os.path.join(tmp, "output", "LLM"))
        peak = tc2.calc_decode_peak_gb()
        cap = float(tc2.DRAM.size) / 2**30
    stats.pop("sampled_blocks", None)
    B = int(job["model"]["model_param"]["global_batch_size"])
    O = int(job["model"]["model_param"]["decode_len"])
    out = {
        "decode_time": decode_time,
        "decode_peak_gib": peak,
        "mem_exceeded": peak > cap,
        "batch": B,
        "prompt": int(job["model"]["model_param"]["seq_len"]) - O,
        "output": O,
        "decode_tok_s": B * O / decode_time if decode_time > 0 else 0.0,
        "ms_per_token": 1e3 * decode_time / O if O else 0.0,
    }
    out.update({f"stat_{k}": v for k, v in stats.items()})
    out.update({k: v for k, v in job.items() if k not in ("hw", "model")})
    return out


def run_job(job: Dict[str, Any]) -> Dict[str, Any]:
    kind = job.get("kind", "full")
    try:
        if kind == "decode":
            return run_decode(job)
        return run_full(job) if kind == "full" else price_call(job)
    except Exception as exc:  # keep the sweep going; record the failure
        out = {k: v for k, v in job.items() if k not in ("hw", "model")}
        out["error"] = repr(exc)
        return out
