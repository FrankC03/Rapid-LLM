# Copyright 2026 NanoCad lab, UCLA
# https://nanocad.ee.ucla.edu/
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
LLM Inference Simulation - Extended Graph Generation for Prefill + Decode

This module extends RAPID-LLM's LLM training simulation to support full inference
workflows including both prefill and autoregressive decode phases.
"""

import math
import os
import shutil
from typing import Any, Callable, Dict, List, Tuple, Optional
from dataclasses import dataclass

from simulate_train_graph import Graph
import llm_util
from train_timing import LLMExecutionDispatcher

def parse_diffusion_settings(project_param: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Project 3: read the block-diffusion knobs from the model YAML's project_param.

    project_param:
      diffusion: true              # off (or absent) = normal autoregressive decode
      block_size: 8                # b: output positions refined together in one block
      rounds_per_block: 4          # R: refinement calls per block
      commit_pass: true            # +1 call per block that writes the final block K/V
      commit_pass_output_head: false  # the commit call needs no logits -> no LM head
      kv_cache: true               # false: LLaDA-style, every call recomputes prompt + all O positions

    Returns None when diffusion is off, so every number stays the original one.
    """
    pp = dict(project_param or {})
    if not bool(pp.get("diffusion", False)):
        return None
    block_size = int(pp.get("block_size", 8))
    rounds = int(pp.get("rounds_per_block", 4))
    if block_size < 1:
        raise ValueError(f"project_param.block_size must be >= 1, got {block_size}")
    if rounds < 1:
        raise ValueError(f"project_param.rounds_per_block must be >= 1, got {rounds}")
    return {
        "block_size": block_size,
        "rounds_per_block": rounds,
        "commit_pass": bool(pp.get("commit_pass", True)),
        "commit_pass_output_head": bool(pp.get("commit_pass_output_head", False)),
        "kv_cache": bool(pp.get("kv_cache", True)),
    }


@dataclass
class InferenceConfig:
    """Configuration for inference simulation parameters."""
    batch_size: int
    seq_len: int  # prefill sequence length
    decode_len: int  # number of decode steps
    hidden_dim: int
    num_heads: int
    kv_heads: int
    intermediate_size: int
    vocab_size: int
    num_layers: int
    use_moe: bool 
    num_experts: int
    top_k: int

    
    moe_dp: int = 1  # inference expert pool expansion (used to size MoE routing group)
    pp: int = 1  # layer parallel
    tp: int = 1  # tensor parallel degree
    cp: int = 1  # context parallel degree
    tp_sp: bool = False  # sequence-parallel toggle
    # Decode sampling configuration
    sample_every: int = 32  # Sample every N decode steps

@dataclass
class DecodeSample:
    """Represents a sampled decode step with execution results."""
    step_id: int
    current_seq_len: int
    execution_time: float
    execution_energy: float
    graph_root: Any
    kv_cache_tokens: int


class DecodeGraph(Graph):
    """
    Graph builder for autoregressive decode phase.

    Extends the base Graph class to handle step-by-step token generation
    with evolving sequence lengths and KV-cache considerations.
    """

    def __init__(
        self,
        config: InferenceConfig,
        hw_config,
        model_config,
        time_calc_cls: Callable[..., Any],
        use_moe,
        num_experts,
        top_k,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.config = config
        self.hw_config = hw_config
        self.model_config = model_config
        self.time_calc_cls = time_calc_cls
        self._decode_sample_root: Optional[str] = None
        self.use_moe = config.use_moe
        self.num_experts = config.num_experts
        self.top_k = config.top_k
        # Mirror MoE configuration expected by shared GEMM utilities
        self.moe_num_experts = int(getattr(config, "num_experts", 1) or 1)
        self.moe_top_k = int(getattr(config, "top_k", 1) or 1)
        model_cfg = getattr(model_config, "model_config", None)
        self.moe_intermediate_size = int(
            getattr(model_cfg, "moe_intermediate_size", getattr(config, "intermediate_size", 0))
        )
        self.n_shared_experts = int(getattr(model_cfg, "n_shared_experts", 0) or 0)
        self.head_dim = getattr(model_cfg, "head_dim", None)
        attention_cfg = getattr(model_cfg, "attention", None)
        self.attention_type = getattr(attention_cfg, "attention_type", "mha")
        self.kv_lora_rank = getattr(attention_cfg, "kv_lora_rank", None)
        self.q_lora_rank = getattr(attention_cfg, "q_lora_rank", None)
        self.qk_nope_head_dim = getattr(attention_cfg, "qk_nope_head_dim", None)
        self.qk_rope_head_dim = getattr(attention_cfg, "qk_rope_head_dim", None)
        self.v_head_dim = getattr(attention_cfg, "v_head_dim", None)
        self.run_type = str(getattr(model_cfg, "run_type", "inference")).lower()
        # Project 3: block diffusion (None = normal autoregressive decode)
        self.diffusion = parse_diffusion_settings(getattr(model_config, "project_param", None) or {})
        self.decode_stats: Dict[str, Any] = {}

    def build_decode_graph(self) -> Tuple[float, List[DecodeSample]]:
        """
        Build decode phase using sample-based approach for efficiency.

        Instead of simulating every decode step, we sample at regular intervals
        and integrate between sample points using linear interpolation.

        Returns:
            Tuple of (total_decode_time, list_of_decode_samples)
        """
        if self.diffusion is not None:
            return self._build_diffusion_decode_graph()

        # Determine decode steps we actually simulate
        sample_points = self._generate_sample_points()

        # Execute graphs at sample points
        decode_samples = []
        query_tokens = 1  # Course helper H2: new tokens per decode call (Projects 3 and 4)
        for step_id in sample_points:
            generated_tokens = step_id + 1
            total_seq_len = self.config.seq_len + generated_tokens

            gemm_shapes = llm_util.process_decode_gemm_shapes(
                self,
                batch_size=self.config.batch_size,
                current_seq_len=total_seq_len,
                d_model=self.config.hidden_dim,
                num_heads=self.config.num_heads,
                kv_heads=self.config.kv_heads,
                intermediate_size=self.moe_intermediate_size if self.use_moe else self.config.intermediate_size,
                vocab_size=self.config.vocab_size,
                model_type=self.model_config.model_config.model_type,
                query_tokens=query_tokens,
            )

            sample_time, sample_energy = self._execute_decode_step(
                step_id=step_id,
                total_seq_len=total_seq_len,
                gemm_shapes=gemm_shapes,
                query_tokens=query_tokens,
            )

            decode_samples.append(
                DecodeSample(
                    step_id=step_id,
                    current_seq_len=total_seq_len,
                    execution_time=sample_time,
                    execution_energy=sample_energy,
                    graph_root=None,
                    kv_cache_tokens=total_seq_len,
                )
            )

        total_decode_time, total_decode_energy = self._integrate_decode_samples(decode_samples)

        # Project 3: the same accounting the diffusion path reports, for AR.
        total_flops = 0.0
        total_hbm = 0.0
        for step in range(self.config.decode_len):
            flops, hbm = self._analytic_call_cost(
                query_tokens=1, context_len=self.config.seq_len + step + 1, output_head=True
            )
            total_flops += flops
            total_hbm += hbm
        self.decode_stats = {
            "mode": "autoregressive",
            "model_calls": int(self.config.decode_len),
            "position_passes": int(self.config.decode_len),
            "decode_flops": total_flops,
            "decode_hbm_bytes": total_hbm,
            "first_output_time": decode_samples[0].execution_time if decode_samples else 0.0,
        }

        return total_decode_time, total_decode_energy, decode_samples

    # ------------------------------------------------------------------
    # Project 3: block diffusion decode
    # ------------------------------------------------------------------
    def _price_call(
        self,
        *,
        label: str,
        query_tokens: int,
        context_len: int,
        output_head: bool,
    ) -> Tuple[float, float]:
        """Price one model call that handles query_tokens positions per sequence
        and attends to context_len keys (cached prefix + the positions themselves)."""
        gemm_shapes = llm_util.process_decode_gemm_shapes(
            self,
            batch_size=self.config.batch_size,
            current_seq_len=context_len,
            d_model=self.config.hidden_dim,
            num_heads=self.config.num_heads,
            kv_heads=self.config.kv_heads,
            intermediate_size=self.moe_intermediate_size if self.use_moe else self.config.intermediate_size,
            vocab_size=self.config.vocab_size,
            model_type=self.model_config.model_config.model_type,
            query_tokens=query_tokens,
        )
        t, e = self._execute_decode_step(
            step_id=0,
            total_seq_len=context_len,
            gemm_shapes=gemm_shapes,
            query_tokens=query_tokens,
            include_output_head=output_head,
            label=label,
        )
        return t, e

    def _analytic_call_cost(self, *, query_tokens: int, context_len: int, output_head: bool) -> Tuple[float, float]:
        """FLOPs and minimum HBM bytes of one call (dense GQA layer + LM head, BF16).

        Used only for reporting (FLOPs, arithmetic intensity); timing comes from
        RAPID-LLM's own GEMM pricing.
        """
        B = self.config.batch_size
        q = int(query_tokens)
        H = self.config.hidden_dim
        L = self.config.num_layers
        V = self.config.vocab_size
        I = self.moe_intermediate_size if self.use_moe else self.config.intermediate_size
        heads = self.config.num_heads
        kvh = self.config.kv_heads
        hd = int(self.head_dim or H // heads)
        q_size = heads * hd
        kv_size = kvh * hd
        gated = llm_util.uses_gated_mlp(self.model_config.model_config.model_type)
        ffn_up = (2 if gated else 1) * I
        top_k = self.moe_top_k if self.use_moe else 1
        per_layer = (
            2 * B * q * H * (q_size + 2 * kv_size)  # QKV
            + 2 * 2 * B * heads * q * hd * context_len  # QK^T and PV
            + 2 * B * q * q_size * H  # output projection
            + top_k * (2 * B * q * H * ffn_up + 2 * B * q * I * H)  # FFN
        )
        flops = L * per_layer + (2 * B * q * H * V if output_head else 0)
        bpe = 2.0  # BF16
        layer_weights = H * (q_size + 2 * kv_size) + q_size * H + (ffn_up + I) * H * top_k
        weight_bytes = bpe * (L * layer_weights + (H * V if output_head else 0))
        kv_tok_bytes = 2 * kv_size * bpe  # K and V per token per layer
        prefix = max(0, context_len - q)
        kv_bytes = L * B * kv_tok_bytes * (prefix + q)  # read prefix + write block
        return float(flops), float(weight_bytes + kv_bytes)

    @staticmethod
    def _sum_over_indices(points: List[Tuple[int, float]], count: int) -> float:
        """Sum f(0..count-1) from sampled (index, value) points, exactly as
        _integrate_decode_samples does for AR steps (seed + trapezoid + flat tail)."""
        total = 0.0
        for idx, (k, v) in enumerate(points):
            if idx == 0:
                total += v
                continue
            k_prev, v_prev = points[idx - 1]
            total += 0.5 * (v_prev + v) * (k - k_prev)
        k_last, v_last = points[-1]
        remaining = count - (k_last + 1)
        if remaining > 0:
            total += remaining * v_last
        return total

    def _build_diffusion_decode_graph(self) -> Tuple[float, float, List[DecodeSample]]:
        """Block diffusion (BD3-LM / Fast-dLLM style) decode schedule.

        Output O is cut into blocks of b positions. Block k (0-based) sees a
        cached prefix of S + k*b tokens. It is refined over R calls; each call
        processes all b positions (q = b) and attends to prefix + block
        (bidirectional inside the block). An optional commit call then writes
        the final K/V of the block, after which it joins the prefix.

        Call time is linear in the context length, so (as for AR steps) only
        some blocks are priced and the rest are interpolated.
        """
        cfg = self.diffusion
        S = int(self.config.seq_len)
        O = int(self.config.decode_len)
        b = int(cfg["block_size"])
        R = int(cfg["rounds_per_block"])
        commit = bool(cfg["commit_pass"])
        commit_head = bool(cfg["commit_pass_output_head"])
        kv_cache = bool(cfg["kv_cache"])

        full_blocks = O // b
        tail = O - full_blocks * b
        n_blocks = full_blocks + (1 if tail else 0)
        calls_per_block = R + (1 if commit else 0)

        def block_shape(k: int, size: int) -> Tuple[int, int]:
            if not kv_cache:
                # LLaDA-style, no cache: every call re-runs the whole canvas
                # (prompt + all O output positions, masked or not).
                return S + O, S + O
            return size, S + k * b + size

        def price_block(k: int, size: int) -> Dict[str, float]:
            q, ctx = block_shape(k, size)
            t_ref, e_ref = self._price_call(
                label=f"block {k} refine", query_tokens=q, context_len=ctx, output_head=True
            )
            t_com = e_com = 0.0
            if commit:
                if commit_head:
                    t_com, e_com = t_ref, e_ref
                else:
                    t_com, e_com = self._price_call(
                        label=f"block {k} commit", query_tokens=q, context_len=ctx, output_head=False
                    )
            return {
                "block": k,
                "size": size,
                "query_tokens": q,
                "context_len": ctx,
                "refine_time": t_ref,
                "commit_time": t_com,
                "block_time": R * t_ref + t_com,
                "block_energy": R * e_ref + e_com,
            }

        sampled: List[Dict[str, float]] = []
        if full_blocks > 0:
            every = max(1, int(self.config.sample_every))
            ks = {0, full_blocks - 1}
            ks.update(range(every - 1, full_blocks, every))
            for k in sorted(ks):
                sampled.append(price_block(k, b))
        tail_block = price_block(full_blocks, tail) if tail else None

        if sampled:
            block_time_full = self._sum_over_indices([(s["block"], s["block_time"]) for s in sampled], full_blocks)
            block_energy_full = self._sum_over_indices([(s["block"], s["block_energy"]) for s in sampled], full_blocks)
            refine_full = R * self._sum_over_indices([(s["block"], s["refine_time"]) for s in sampled], full_blocks)
            commit_full = self._sum_over_indices([(s["block"], s["commit_time"]) for s in sampled], full_blocks)
        else:
            block_time_full = block_energy_full = refine_full = commit_full = 0.0
        total_time = block_time_full + (tail_block["block_time"] if tail_block else 0.0)
        total_energy = block_energy_full + (tail_block["block_energy"] if tail_block else 0.0)
        refine_total = refine_full + (R * tail_block["refine_time"] if tail_block else 0.0)
        commit_total = commit_full + (tail_block["commit_time"] if tail_block else 0.0)

        # Exact call / FLOP accounting over every block (cheap, analytic).
        total_flops = 0.0
        total_hbm = 0.0
        position_passes = 0
        for k in range(n_blocks):
            size = b if k < full_blocks else tail
            q, ctx = block_shape(k, size)
            f_ref, m_ref = self._analytic_call_cost(query_tokens=q, context_len=ctx, output_head=True)
            total_flops += R * f_ref
            total_hbm += R * m_ref
            position_passes += R * q
            if commit:
                f_com, m_com = self._analytic_call_cost(query_tokens=q, context_len=ctx, output_head=commit_head)
                total_flops += f_com
                total_hbm += m_com
                position_passes += q

        all_blocks = sampled + ([tail_block] if tail_block else [])
        first = all_blocks[0]
        last = all_blocks[-1]
        self.decode_stats = {
            "mode": "block_diffusion",
            "block_size": b,
            "rounds_per_block": R,
            "commit_pass": commit,
            "commit_pass_output_head": commit_head,
            "kv_cache": kv_cache,
            "num_blocks": n_blocks,
            "calls_per_block": calls_per_block,
            "model_calls": n_blocks * calls_per_block,
            "position_passes": position_passes,
            "decode_flops": total_flops,
            "decode_hbm_bytes": total_hbm,
            "refine_time_total": refine_total,
            "commit_time_total": commit_total,
            # first output tokens are final after the R refine calls of block 0
            "first_output_time": R * first["refine_time"],
            "first_block_time": first["block_time"],
            "last_block_time": last["block_time"],
            "first_block_refine_call": first["refine_time"],
            "first_block_commit_call": first["commit_time"],
            "last_block_refine_call": last["refine_time"],
            "last_block_commit_call": last["commit_time"],
            "sampled_blocks": all_blocks,
        }
        print(
            f"[diffusion] O={O}, b={b}, R={R}, commit_pass={commit}, kv_cache={kv_cache}: "
            f"blocks={n_blocks}, model calls={n_blocks * calls_per_block}, position-passes={position_passes}"
        )
        print(
            f"[diffusion] block 0: refine call={first['refine_time']:.5f}s, commit call={first['commit_time']:.5f}s, "
            f"block={first['block_time']:.5f}s; last block: {last['block_time']:.5f}s"
        )
        print(
            f"[diffusion] total decode time: {total_time:.4f}s (refine {refine_total:.4f}s + commit {commit_total:.4f}s), "
            f"decode FLOPs={total_flops:.3e}"
        )

        # One DecodeSample per priced block (step_id = first output token of the block).
        samples = [
            DecodeSample(
                step_id=int(blk["block"]) * b,
                current_seq_len=int(blk["context_len"]),
                execution_time=float(blk["block_time"]),
                execution_energy=float(blk["block_energy"]),
                graph_root=None,
                kv_cache_tokens=int(blk["context_len"]),
            )
            for blk in all_blocks
        ]
        return total_time, total_energy, samples

    def _generate_sample_points(self) -> List[int]:
        """Generate decode step sample points based on sampling configuration."""
        sample_points = []

        # Always sample step 0 (first decode step)
        sample_points.append(0)

        # Sample at regular intervals
        for step_id in range(self.config.sample_every - 1, self.config.decode_len, self.config.sample_every):
            sample_points.append(step_id)

        # Always sample the last step if configured
        last_step = self.config.decode_len - 1
        if last_step not in sample_points:
            sample_points.append(last_step)

        return sorted(sample_points)

    def _execute_decode_step(
        self,
        *,
        step_id: int,
        total_seq_len: int,
        gemm_shapes: Dict[str, Tuple[int, ...]],
        query_tokens: int = 1,
        include_output_head: bool = True,
        label: Optional[str] = None,
    ) -> float:
        """Execute decode step using appropriate RAPID-LLM execution mode."""

        if not self.hw_config or not self.model_config:
            raise RuntimeError("Hardware config and model config are required for decode step execution.")
        if not self.time_calc_cls:
            raise RuntimeError("time_calc_cls must be provided for decode execution.")

        temp_time_calc = self.time_calc_cls(
            hw_config=self.hw_config,
            model_config=self.model_config,
            mode="LLM",
            output_dir="./output/LLM/",
        )

        base_dir = temp_time_calc.output_dir.rstrip(os.sep)
        sample_dir = None
        if self._debug_graphs_enabled():
            sample_dir = os.path.join(base_dir, "decode_samples", f"step_{step_id:04d}")
            root_dir = os.path.dirname(sample_dir)
            if self._decode_sample_root is None:
                self._decode_sample_root = root_dir
                if os.path.isdir(root_dir):
                    shutil.rmtree(root_dir, ignore_errors=True)
            os.makedirs(sample_dir, exist_ok=True)
            gemm_shapes_file = os.path.join(sample_dir, "decode_gemm_shapes.txt")
            with open(gemm_shapes_file, "w", encoding="utf-8") as f:
                for key, shape in gemm_shapes.items():
                    f.write(f"{key}: {shape}\n")
            prev_output_dir = temp_time_calc.output_dir
            temp_time_calc.output_dir = sample_dir

        execution_graphs, energy = temp_time_calc.prepare_decode_graphs(
            batch_size=self.config.batch_size,
            total_seq_len=total_seq_len,
            gemm_shapes=gemm_shapes,
            query_tokens=query_tokens,
            include_output_head=include_output_head,
        )
        (
            pipeline_graph,
            pipeline_root,
            _,
            _,
            transformer_graph,
            transformer_forward_root,
            transformer_backward_root,
            moe_transformer_graph,
            moe_transformer_forward_root,
            moe_transformer_backward_root,
            interconnect_params,
        ) = execution_graphs

        dispatcher = LLMExecutionDispatcher(
            time_calc=temp_time_calc,
            pipeline_graph=pipeline_graph,
            pipeline_root=pipeline_root,
            interconnect_params=interconnect_params,
            transformer_graph=transformer_graph,
            transformer_forward_root=transformer_forward_root,
            transformer_backward_root=transformer_backward_root,
            moe_transformer_graph=moe_transformer_graph,
            moe_transformer_forward_root=moe_transformer_forward_root,
            moe_transformer_backward_root=moe_transformer_backward_root,
        )

        result = dispatcher.run(temp_time_calc.execution_mode)
        if sample_dir:
            temp_time_calc.output_dir = prev_output_dir
            print(
                f"[decode] sample step {step_id}: seq_len={total_seq_len}, "
                f"time={result.total_time:.4f}s, artifacts={sample_dir}"
            )
        elif label is not None:
            print(
                f"[decode] {label}: q={query_tokens}, ctx={total_seq_len}, "
                f"head={'on' if include_output_head else 'off'}, time={result.total_time:.5f}s"
            )
        else:
            print(
                f"[decode] sample step {step_id}: seq_len={total_seq_len}, "
                f"time={result.total_time:.4f}s"
            )
        return result.total_time, energy

    def _integrate_decode_samples(self, samples: List[DecodeSample]) -> float:
        """
        Integrate execution times between sample points using linear interpolation.

        Since attention cost grows linearly, we can use trapezoid rule integration
        to get accurate total time from sparse samples.
        """
        if not samples:
            raise ValueError("No decode samples available for integration")

        total_time = 0.0
        total_energy = 0.0

        for idx, sample in enumerate(samples):
            if idx == 0:
                total_time += sample.execution_time
                total_energy += sample.execution_energy
                if self._debug_graphs_enabled():
                    print(
                        f"[decode] integration seed step {sample.step_id:02d}: "
                        f"time={sample.execution_time:.4f}s, energy={sample.execution_energy:.4f}J"
                    )
                continue

            prev_sample = samples[idx - 1]
            step_gap = sample.step_id - prev_sample.step_id
            if step_gap <= 0:
                raise ValueError("Sample points must be strictly increasing")

            midpoint = 0.5 * (prev_sample.execution_time + sample.execution_time)
            segment_time = midpoint * step_gap
            total_time += segment_time

            midpoint_energy = 0.5 * (prev_sample.execution_energy + sample.execution_energy)
            segment_energy = midpoint_energy * step_gap
            total_energy += segment_energy

            print(
                f"[decode] integration segment {prev_sample.step_id}->{sample.step_id}: "
                f"width={step_gap}, midpoint={midpoint:.4f}s, contribution={segment_time:.4f}s"
            )

        last_sample = samples[-1]
        remaining_steps = self.config.decode_len - (last_sample.step_id + 1)
        if remaining_steps > 0:
            tail_time = remaining_steps * last_sample.execution_time
            total_time += tail_time
            total_energy += remaining_steps * last_sample.execution_energy
            print(
                f"[decode] integration tail from {last_sample.step_id} covering {remaining_steps} steps: "
                f"contribution={tail_time:.4f}s"
            )

        print(
            f"[decode] total interpolated decode time: {total_time:.4f}s, energy: {total_energy:.4f}J "
            f"from {len(samples)} samples"
        )

        return total_time, total_energy

    def _debug_graphs_enabled(self) -> bool:
        flag = os.environ.get("RAPID_VISUALIZE_GRAPHS")
        if flag is None:
            return False
        return flag.strip().lower() not in {"", "0", "false", "no"}



class InferenceEngine:
    """
    Main orchestrator for complete LLM inference simulation.

    Manages the transition from prefill to decode phases and coordinates
    the overall inference execution using existing RAPID-LLM infrastructure.
    """

    def __init__(
        self,
        config: InferenceConfig,
        hw_config=None,
        model_config=None,
        *,
        time_calc_cls: Optional[Callable[..., Any]] = None,
    ):
        self.config = config
        self.hw_config = hw_config
        self.model_config = model_config
        self.prefill_graph: Optional[Graph] = None
        self.decode_graph: Optional[DecodeGraph] = None
        self.time_calc_cls = time_calc_cls


    def _build_decode_graph(self) -> Tuple[float, List[DecodeSample]]:
        """
        Build decode phase using sample-based approach with proper RAPID-LLM integration.

        Returns:
            Tuple of (total_decode_time, decode_samples)
        """
        self.decode_graph = self.make_decode_graph()
        return self.decode_graph.build_decode_graph()

    def make_decode_graph(self) -> "DecodeGraph":
        """Build the DecodeGraph without running it (Project 3 scripts use it to
        price single calls via DecodeGraph._price_call)."""
        if self.time_calc_cls is None:
            raise RuntimeError("InferenceEngine requires time_calc_cls for decode graph building.")

        return DecodeGraph(
            config=self.config,
            mode="inference",
            dp=1,
            pp=self.config.pp,
            tp=self.config.tp,
            cp=self.config.cp,
            ep=self.config.moe_dp,
            comp_times={},
            comm_metadata={},
            misc_metadata={
                "sequence_parallel": self.config.tp_sp,
            },
            hw_config=self.hw_config,
            model_config=self.model_config,
            time_calc_cls=self.time_calc_cls,
            use_moe=self.config.use_moe,
            num_experts=self.config.num_experts,
            top_k=self.config.top_k,
        )
