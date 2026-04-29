import argparse
import csv
import json
import os
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from lm_eval import simple_evaluate
from lm_eval.api.registry import register_model
from lm_eval.models.mamba_lm import MambaLMWrapper
from tqdm import tqdm

DEFAULT_TASKS = (
    "arc_easy",
    "arc_challenge",
    "hellaswag",
    "lambada_openai",
    "openbookqa",
    "winogrande",
)

DEFAULT_VARIANTS = (
    "baseline",
    "svd",
    "svd_search_param",
    "svd_search_ppl",
    "asvd",
    "asvd_search_param",
    "asvd_search_ppl",
    "svdllm",
    "svdllm_search_param",
    "svdllm_search_ppl",
)

MODEL_CONFIGS = {
    "130m": {
        "label": "Mamba2-130M",
        "pretrained": "state-spaces/mamba2-130m",
        "rank": 256,
        "batch_size": 16,
        "calib_batch_size": 4,
        "output_dir": "mamba2_130m_inprojx_outproj_llm_eval_compare",
    },
    "2p7b": {
        "label": "Mamba2-2.7B",
        "pretrained": "state-spaces/mamba2-2.7b",
        "rank": 512,
        "batch_size": 16,
        "calib_batch_size": 2,
        "output_dir": "mamba2_2p7b_inprojx_outproj_llm_eval_compare",
    },
}


def _json_default(obj):
    if callable(obj):
        return getattr(obj, "__qualname__", repr(obj))
    if hasattr(obj, "item"):
        try:
            return obj.item()
        except Exception:
            pass
    return str(obj)


def disable_mamba2_mem_eff_path(model: torch.nn.Module) -> None:
    for module in model.modules():
        if hasattr(module, "use_mem_eff_path"):
            module.use_mem_eff_path = False


def build_cache_paths(cache_dir: str, dataset_id: str, dataset_config: str, split: str, seq_len: int, max_tokens: int | None):
    os.makedirs(cache_dir, exist_ok=True)
    ids_path = os.path.join(cache_dir, f"{dataset_id}_{dataset_config}_{split}_neox_ids.pt")
    blocks_path = os.path.join(cache_dir, f"{dataset_id}_{dataset_config}_{split}_blocks_{seq_len}_{max_tokens}.pt")
    return ids_path, blocks_path


def load_or_build_ids(
    cache_dir: str,
    dataset_id: str,
    dataset_config: str,
    split: str,
    tokenizer,
) -> torch.Tensor:
    ids_path, _ = build_cache_paths(cache_dir, dataset_id, dataset_config, split, seq_len=2048, max_tokens=None)
    if os.path.exists(ids_path):
        return torch.load(ids_path, map_location="cpu")

    ds = load_dataset(dataset_id, dataset_config, split=split)
    text = "\n\n".join(t for t in ds["text"] if t and t.strip())
    ids = tokenizer(text, return_tensors="pt")["input_ids"][0].contiguous()
    torch.save(ids, ids_path)
    return ids


def load_or_build_blocks(
    cache_dir: str,
    dataset_id: str,
    dataset_config: str,
    split: str,
    ids_1d: torch.Tensor,
    seq_len: int,
    max_tokens: int | None,
) -> torch.Tensor:
    _, blocks_path = build_cache_paths(cache_dir, dataset_id, dataset_config, split, seq_len=seq_len, max_tokens=max_tokens)
    if os.path.exists(blocks_path):
        return torch.load(blocks_path, map_location="cpu")

    if max_tokens is not None and ids_1d.numel() > max_tokens:
        ids_1d = ids_1d[:max_tokens]

    n_blocks = (ids_1d.numel() - 1) // seq_len
    usable = n_blocks * seq_len
    ids_1d = ids_1d[: usable + 1]
    blocks = ids_1d.unfold(0, seq_len + 1, seq_len).contiguous()
    torch.save(blocks, blocks_path)
    return blocks


def _normalized_candidate_ratios(param_ratio_candidates: List[float]) -> List[float]:
    return [float(f"{float(ratio):.8f}") for ratio in param_ratio_candidates]


def _load_ratio_cache(
    cache_path: str | None,
    *,
    method_tag: str,
    candidate_ratios: List[float],
    param_ratio_target: float,
    ppl_target: float,
) -> Dict[int, float] | None:
    if not cache_path or not os.path.exists(cache_path):
        return None
    cached = torch.load(cache_path, map_location="cpu")
    if not isinstance(cached, dict) or "metadata" not in cached or "ratios" not in cached:
        return None
    metadata = cached["metadata"]
    if metadata.get("method_tag") != method_tag:
        return None
    if _normalized_candidate_ratios(metadata.get("candidate_ratios", [])) != _normalized_candidate_ratios(candidate_ratios):
        return None
    if float(metadata.get("param_ratio_target", -1.0)) != float(param_ratio_target):
        return None
    if float(metadata.get("ppl_target", -1.0)) != float(ppl_target):
        return None
    ratios = cached["ratios"]
    return {int(layer_idx): float(ratio) for layer_idx, ratio in ratios.items()}


def _save_ratio_cache(
    cache_path: str | None,
    *,
    method_tag: str,
    candidate_ratios: List[float],
    param_ratio_target: float,
    ppl_target: float,
    ratios: Dict[int, float],
) -> None:
    if not cache_path:
        return
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    torch.save(
        {
            "metadata": {
                "version": 1,
                "method_tag": method_tag,
                "candidate_ratios": _normalized_candidate_ratios(candidate_ratios),
                "param_ratio_target": float(param_ratio_target),
                "ppl_target": float(ppl_target),
            },
            "ratios": {int(layer_idx): float(ratio) for layer_idx, ratio in ratios.items()},
        },
        cache_path,
    )


def get_inproj_x_bounds(mixer) -> tuple[int, int]:
    d_mlp = (mixer.in_proj.out_features - 2 * mixer.d_ssm - 2 * mixer.ngroups * mixer.d_state - mixer.nheads) // 2
    start = 2 * d_mlp + mixer.d_ssm
    end = start + mixer.d_ssm
    return int(start), int(end)


def get_inproj_x_weight(layer) -> torch.Tensor:
    start, end = get_inproj_x_bounds(layer.mixer)
    return layer.mixer.in_proj.weight[start:end]


def _snapshot_inprojx_weights(model) -> Dict[int, torch.Tensor]:
    return {
        idx: get_inproj_x_weight(layer).detach().to("cpu", dtype=torch.float16).clone()
        for idx, layer in enumerate(model.backbone.layers)
    }


@torch.no_grad()
def _restore_inprojx_weights(model, weight_cache: Dict[int, torch.Tensor]) -> None:
    for idx, layer in enumerate(model.backbone.layers):
        start, end = get_inproj_x_bounds(layer.mixer)
        layer.mixer.in_proj.weight[start:end].copy_(
            weight_cache[idx].to(device=layer.mixer.in_proj.weight.device, dtype=layer.mixer.in_proj.weight.dtype)
        )


@torch.no_grad()
def _apply_reconstruct_to_inprojx_layers(
    model,
    ratios_by_layer: Dict[int, float],
    reconstruct_fn,
) -> None:
    for idx, layer in enumerate(model.backbone.layers):
        ratio = ratios_by_layer.get(idx, 1.0)
        if ratio >= 1.0:
            continue
        weight = get_inproj_x_weight(layer)
        rank = rank_from_param_ratio(weight.shape, ratio)
        approx = reconstruct_fn(idx, weight.detach(), rank)
        start, end = get_inproj_x_bounds(layer.mixer)
        layer.mixer.in_proj.weight[start:end].copy_(approx.to(device=weight.device, dtype=weight.dtype))


def _combined_param_ratio(model, ratios_by_layer: Dict[int, float]) -> float:
    total = 0.0
    compressed = 0.0
    for idx, layer in enumerate(model.backbone.layers):
        params = float(get_inproj_x_weight(layer).numel())
        total += params
        compressed += params * ratios_by_layer.get(idx, 1.0)
    return compressed / max(1.0, total)


@torch.no_grad()
def calibrate_layer_sensitivity(
    model,
    blocks_cpu: torch.Tensor,
    param_ratio_candidates: List[float],
    reconstruct_fn,
    device: str,
    batch_size: int,
    progress_desc: str,
    cache_path: str | None = None,
) -> Dict[int, Dict[float, float]]:
    normalized_candidates = _normalized_candidate_ratios(param_ratio_candidates)
    cached_sensitivity: Dict[int, Dict[float, float]] = {}
    cached_candidates: List[float] = []
    if cache_path and os.path.exists(cache_path):
        cached = torch.load(cache_path, map_location="cpu")
        if isinstance(cached, dict) and "metadata" in cached and "sensitivity" in cached:
            cached_candidates = _normalized_candidate_ratios(cached["metadata"].get("candidate_ratios", []))
            cached_sensitivity = {
                int(layer_idx): {float(ratio): float(ppl) for ratio, ppl in values.items()}
                for layer_idx, values in cached["sensitivity"].items()
            }

    base_weights = _snapshot_inprojx_weights(model)
    sensitivity: Dict[int, Dict[float, float]] = {
        idx: dict(cached_sensitivity.get(idx, {}))
        for idx in base_weights.keys()
    }
    missing = 0
    for idx in base_weights.keys():
        for ratio in param_ratio_candidates:
            if float(ratio) not in sensitivity[idx]:
                missing += 1
    if missing == 0:
        return sensitivity

    pbar = tqdm(total=missing, desc=progress_desc, leave=False)
    for idx, layer in enumerate(model.backbone.layers):
        for ratio in param_ratio_candidates:
            if float(ratio) in sensitivity[idx]:
                continue
            _restore_inprojx_weights(model, base_weights)
            weight = get_inproj_x_weight(layer)
            rank = rank_from_param_ratio(weight.shape, ratio)
            approx = reconstruct_fn(idx, weight.detach(), rank)
            start, end = get_inproj_x_bounds(layer.mixer)
            layer.mixer.in_proj.weight[start:end].copy_(approx.to(device=weight.device, dtype=weight.dtype))
            ppl = evaluate_calibration_perplexity(model, blocks_cpu, device=device, batch_size=batch_size)
            sensitivity[idx][float(ratio)] = float(ppl)
            pbar.update(1)
    pbar.close()
    _restore_inprojx_weights(model, base_weights)
    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        merged_candidates = sorted(set(cached_candidates + normalized_candidates))
        torch.save({"metadata": {"version": 1, "candidate_ratios": merged_candidates}, "sensitivity": sensitivity}, cache_path)
    return sensitivity


@torch.no_grad()
def search_layer_ratios(
    model,
    blocks_cpu: torch.Tensor,
    sensitivity_dict: Dict[int, Dict[float, float]],
    reconstruct_fn,
    device: str,
    batch_size: int,
    param_ratio_target: float = -1.0,
    ppl_target: float = -1.0,
) -> Dict[int, float]:
    if param_ratio_target <= 0 and ppl_target <= 0:
        raise ValueError("Need either param_ratio_target > 0 or ppl_target > 0")
    base_weights = _snapshot_inprojx_weights(model)
    sensitivity_list: List[tuple[int, float, float]] = []
    for layer_idx, values in sensitivity_dict.items():
        for ratio, ppl in values.items():
            if ratio >= 1.0:
                continue
            sensitivity_list.append((layer_idx, float(ratio), float(ppl)))
    sorted_sensitivity = sorted(sensitivity_list, key=lambda x: -x[2])
    low = 0
    high = len(sorted_sensitivity) - 1
    best_ratios = {idx: 1.0 for idx in sensitivity_dict.keys()}
    best_overall_ratio = _combined_param_ratio(model, best_ratios)
    while low < high:
        mid = (low + high) // 2
        candidate = {idx: 1.0 for idx in sensitivity_dict.keys()}
        for layer_idx, ratio, _ppl in sorted_sensitivity[mid:]:
            candidate[layer_idx] = min(candidate[layer_idx], ratio)
        if ppl_target > 0:
            _restore_inprojx_weights(model, base_weights)
            _apply_reconstruct_to_inprojx_layers(model, candidate, reconstruct_fn)
            ppl = evaluate_calibration_perplexity(model, blocks_cpu, device=device, batch_size=batch_size)
            if ppl < ppl_target:
                best_ratios = candidate
                best_overall_ratio = _combined_param_ratio(model, candidate)
                high = mid
            else:
                low = mid + 1
        else:
            ratio = _combined_param_ratio(model, candidate)
            if ratio > param_ratio_target:
                high = mid
                best_ratios = candidate
                best_overall_ratio = ratio
            else:
                low = mid + 1
    if low == high:
        final_candidate = {idx: 1.0 for idx in sensitivity_dict.keys()}
        for layer_idx, ratio, _ppl in sorted_sensitivity[low:]:
            final_candidate[layer_idx] = min(final_candidate[layer_idx], ratio)
        final_overall_ratio = _combined_param_ratio(model, final_candidate)
        if ppl_target > 0:
            _restore_inprojx_weights(model, base_weights)
            _apply_reconstruct_to_inprojx_layers(model, final_candidate, reconstruct_fn)
            final_ppl = evaluate_calibration_perplexity(model, blocks_cpu, device=device, batch_size=batch_size)
            if final_ppl < ppl_target and final_overall_ratio < best_overall_ratio:
                best_ratios = final_candidate
        elif final_overall_ratio > param_ratio_target and final_overall_ratio < best_overall_ratio:
            best_ratios = final_candidate
    _restore_inprojx_weights(model, base_weights)
    return best_ratios


@torch.no_grad()
def apply_layer_search(
    model,
    blocks_cpu: torch.Tensor,
    param_ratio_candidates: List[float],
    reconstruct_fn,
    device: str,
    batch_size: int,
    progress_desc: str,
    method_tag: str,
    sensitivity_cache_path: str | None = None,
    ratio_cache_path: str | None = None,
    param_ratio_target: float = 0.9,
    ppl_target: float = -1.0,
) -> Dict[int, float]:
    cached_ratios = _load_ratio_cache(
        ratio_cache_path,
        method_tag=method_tag,
        candidate_ratios=param_ratio_candidates,
        param_ratio_target=param_ratio_target,
        ppl_target=ppl_target,
    )
    if cached_ratios is not None:
        _apply_reconstruct_to_inprojx_layers(model, cached_ratios, reconstruct_fn)
        return cached_ratios
    sensitivity = calibrate_layer_sensitivity(
        model=model,
        blocks_cpu=blocks_cpu,
        param_ratio_candidates=param_ratio_candidates,
        reconstruct_fn=reconstruct_fn,
        device=device,
        batch_size=batch_size,
        progress_desc=progress_desc,
        cache_path=sensitivity_cache_path,
    )
    ratios = search_layer_ratios(
        model=model,
        blocks_cpu=blocks_cpu,
        sensitivity_dict=sensitivity,
        reconstruct_fn=reconstruct_fn,
        device=device,
        batch_size=batch_size,
        param_ratio_target=param_ratio_target,
        ppl_target=ppl_target,
    )
    _save_ratio_cache(
        ratio_cache_path,
        method_tag=method_tag,
        candidate_ratios=param_ratio_candidates,
        param_ratio_target=param_ratio_target,
        ppl_target=ppl_target,
        ratios=ratios,
    )
    _apply_reconstruct_to_inprojx_layers(model, ratios, reconstruct_fn)
    return ratios


def apply_svd_layer_search(
    model,
    blocks_cpu: torch.Tensor,
    param_ratio_candidates: List[float],
    device: str,
    batch_size: int,
    sensitivity_cache_path: str | None = None,
    ratio_cache_path: str | None = None,
    param_ratio_target: float = 0.9,
    ppl_target: float = -1.0,
) -> Dict[int, float]:
    return apply_layer_search(
        model=model,
        blocks_cpu=blocks_cpu,
        param_ratio_candidates=param_ratio_candidates,
        reconstruct_fn=lambda _idx, weight, rank: truncated_svd_reconstruct(weight, rank),
        device=device,
        batch_size=batch_size,
        progress_desc="SVD in_proj.x sensitivity",
        method_tag="svd_inprojx",
        sensitivity_cache_path=sensitivity_cache_path,
        ratio_cache_path=ratio_cache_path,
        param_ratio_target=param_ratio_target,
        ppl_target=ppl_target,
    )


def apply_asvd_layer_search(
    model,
    blocks_cpu: torch.Tensor,
    act_scales: Dict[int, torch.Tensor],
    alpha: float,
    param_ratio_candidates: List[float],
    device: str,
    batch_size: int,
    sensitivity_cache_path: str | None = None,
    ratio_cache_path: str | None = None,
    param_ratio_target: float = 0.9,
    ppl_target: float = -1.0,
) -> Dict[int, float]:
    return apply_layer_search(
        model=model,
        blocks_cpu=blocks_cpu,
        param_ratio_candidates=param_ratio_candidates,
        reconstruct_fn=lambda idx, weight, rank: asvd_reconstruct(weight, rank, act_scales[idx], alpha),
        device=device,
        batch_size=batch_size,
        progress_desc="ASVD in_proj.x sensitivity",
        method_tag=f"asvd_inprojx_alpha_{float(alpha):.8f}",
        sensitivity_cache_path=sensitivity_cache_path,
        ratio_cache_path=ratio_cache_path,
        param_ratio_target=param_ratio_target,
        ppl_target=ppl_target,
    )


def apply_svdllm_layer_search(
    model,
    blocks_cpu: torch.Tensor,
    whiteners: Dict[int, torch.Tensor],
    param_ratio_candidates: List[float],
    device: str,
    batch_size: int,
    sensitivity_cache_path: str | None = None,
    ratio_cache_path: str | None = None,
    param_ratio_target: float = 0.9,
    ppl_target: float = -1.0,
) -> Dict[int, float]:
    return apply_layer_search(
        model=model,
        blocks_cpu=blocks_cpu,
        param_ratio_candidates=param_ratio_candidates,
        reconstruct_fn=lambda idx, weight, rank: svdllm_reconstruct(weight, rank, whiteners[idx]),
        device=device,
        batch_size=batch_size,
        progress_desc="SVD-LLM in_proj.x sensitivity",
        method_tag="svdllm_inprojx",
        sensitivity_cache_path=sensitivity_cache_path,
        ratio_cache_path=ratio_cache_path,
        param_ratio_target=param_ratio_target,
        ppl_target=ppl_target,
    )


@torch.no_grad()
def collect_inprojx_abs_mean_scales(
    model,
    blocks_cpu: torch.Tensor,
    device: str,
    n_seqs: int,
    batch_size: int,
) -> Dict[int, torch.Tensor]:
    layer_sums: Dict[int, torch.Tensor] = {}
    layer_counts: Dict[int, int] = {}
    hooks = []

    def make_hook(layer_idx: int):
        def hook(_module, inputs):
            x = inputs[0].detach()
            stat = x.abs().mean(dim=(0, 1)).to("cpu")
            if layer_idx not in layer_sums:
                layer_sums[layer_idx] = stat
                layer_counts[layer_idx] = 1
            else:
                layer_sums[layer_idx] += stat
                layer_counts[layer_idx] += 1
        return hook

    for idx, layer in enumerate(model.backbone.layers):
        hooks.append(layer.mixer.in_proj.register_forward_pre_hook(make_hook(idx)))

    n_blocks = min(int(n_seqs), blocks_cpu.size(0))
    for start in range(0, n_blocks, batch_size):
        batch = blocks_cpu[start : start + batch_size].to(device, non_blocking=True)
        x = batch[:, :-1]
        _ = model(x).logits

    for hook in hooks:
        hook.remove()

    return {
        idx: layer_sums[idx] / max(1, layer_counts[idx])
        for idx in sorted(layer_sums)
    }


def truncated_svd_reconstruct(weight: torch.Tensor, rank: int) -> torch.Tensor:
    u, s, vh = torch.linalg.svd(weight.float(), full_matrices=False)
    r = min(rank, s.numel())
    return (u[:, :r] * s[:r].unsqueeze(0)) @ vh[:r, :]


def asvd_reconstruct(weight: torch.Tensor, rank: int, act_scale: torch.Tensor, alpha: float) -> torch.Tensor:
    scale = act_scale.to(device=weight.device, dtype=torch.float32).clamp_min(1e-6).pow(alpha)
    scaled_weight = weight.float() * scale.view(1, -1)
    scaled_low_rank = truncated_svd_reconstruct(scaled_weight, rank)
    return scaled_low_rank / scale.view(1, -1)


@torch.no_grad()
def collect_inprojx_whiteners(
    model,
    blocks_cpu: torch.Tensor,
    device: str,
    n_seqs: int,
    batch_size: int,
    shrinkage: float = 0.0,
) -> Dict[int, torch.Tensor]:
    dim = model.backbone.layers[0].mixer.in_proj.in_features
    cov_sums: Dict[int, torch.Tensor] = {
        idx: torch.zeros((dim, dim), dtype=torch.float32)
        for idx, _ in enumerate(model.backbone.layers)
    }
    counts: Dict[int, int] = {idx: 0 for idx, _ in enumerate(model.backbone.layers)}
    hooks = []

    def make_hook(layer_idx: int):
        def hook(_module, inputs):
            x = inputs[0].detach().float()
            x2 = x.reshape(-1, x.shape[-1])
            cov_sums[layer_idx].add_(x2.transpose(0, 1).matmul(x2).cpu())
            counts[layer_idx] += x2.shape[0]
        return hook

    for idx, layer in enumerate(model.backbone.layers):
        hooks.append(layer.mixer.in_proj.register_forward_pre_hook(make_hook(idx)))

    n_blocks = min(int(n_seqs), blocks_cpu.size(0))
    for start in tqdm(range(0, n_blocks, batch_size), desc="Calib in_proj.x whitener", leave=False):
        batch = blocks_cpu[start : start + batch_size].to(device, non_blocking=True)
        x = batch[:, :-1]
        _ = model(x).logits

    for hook in hooks:
        hook.remove()

    whiteners: Dict[int, torch.Tensor] = {}
    eye = torch.eye(dim, dtype=torch.float32)
    for idx in cov_sums:
        cov = cov_sums[idx] / max(1, counts[idx])
        cov = 0.5 * (cov + cov.transpose(0, 1))
        if shrinkage > 0.0:
            diag_cov = torch.diag(torch.diag(cov))
            cov = (1.0 - shrinkage) * cov + shrinkage * diag_cov
        jitter = 1e-6 * cov.diag().mean().clamp_min(1.0).item()
        whiteners[idx] = torch.linalg.cholesky(cov + jitter * eye)
    return whiteners


def svdllm_reconstruct(weight: torch.Tensor, rank: int, whitener: torch.Tensor) -> torch.Tensor:
    s_chol = whitener.to(device=weight.device, dtype=torch.float32)
    eps = 1e-6
    s_chol = s_chol + eps * torch.eye(s_chol.shape[0], dtype=s_chol.dtype, device=s_chol.device)
    w_scaled = weight.float().matmul(s_chol)
    w_scaled_lowrank = truncated_svd_reconstruct(w_scaled, rank)
    return torch.linalg.solve_triangular(
        s_chol.transpose(0, 1),
        w_scaled_lowrank.transpose(0, 1),
        upper=True,
    ).transpose(0, 1)


def svdllm_factorize(weight: torch.Tensor, rank: int, whitener: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    s_chol = whitener.to(device=weight.device, dtype=torch.float32)
    eps = 1e-6
    s_chol = s_chol + eps * torch.eye(s_chol.shape[0], dtype=s_chol.dtype, device=s_chol.device)
    u, s, vh = torch.linalg.svd(weight.float().matmul(s_chol), full_matrices=False)
    r = min(rank, s.numel())
    s_root = s[:r].clamp_min(0).sqrt()
    wu = u[:, :r] * s_root.unsqueeze(0)
    wv_scaled = s_root.unsqueeze(1) * vh[:r, :]
    wv = torch.linalg.solve_triangular(
        s_chol.transpose(0, 1),
        wv_scaled.transpose(0, 1),
        upper=True,
    ).transpose(0, 1)
    return wu, wv


class SVDLLMFactorizedInProjXLinear(nn.Module):
    def __init__(
        self,
        prefix_weight: torch.Tensor,
        wu: torch.Tensor,
        wv: torch.Tensor,
        suffix_weight: torch.Tensor,
        bias: torch.Tensor | None,
        adapter_rank: int,
    ) -> None:
        super().__init__()
        self.prefix_out = int(prefix_weight.shape[0])
        self.out_features = int(wu.shape[0])
        self.rank = int(wu.shape[1])
        self.in_features = int(wv.shape[1])
        self.suffix_out = int(suffix_weight.shape[0])
        self.adapter_rank = max(0, min(int(adapter_rank), self.rank))

        self.prefix_weight = nn.Parameter(prefix_weight.detach().to(dtype=torch.float32), requires_grad=False)
        self.wu_base = nn.Parameter(wu.detach().to(dtype=torch.float32), requires_grad=False)
        self.wv_base = nn.Parameter(wv.detach().to(dtype=torch.float32), requires_grad=False)
        self.suffix_weight = nn.Parameter(suffix_weight.detach().to(dtype=torch.float32), requires_grad=False)
        if bias is None:
            self.register_parameter("bias", None)
        else:
            self.bias = nn.Parameter(bias.detach().to(dtype=torch.float32), requires_grad=False)

        if self.adapter_rank > 0:
            self.wu_A = nn.Parameter(torch.zeros((self.adapter_rank, self.rank), dtype=torch.float32))
            self.wu_B = nn.Parameter(torch.zeros((self.out_features, self.adapter_rank), dtype=torch.float32))
            self.wv_A = nn.Parameter(torch.zeros((self.adapter_rank, self.in_features), dtype=torch.float32))
            self.wv_B = nn.Parameter(torch.zeros((self.rank, self.adapter_rank), dtype=torch.float32))
            nn.init.kaiming_uniform_(self.wu_A, a=5**0.5)
            nn.init.kaiming_uniform_(self.wv_A, a=5**0.5)
        else:
            self.register_parameter("wu_A", None)
            self.register_parameter("wu_B", None)
            self.register_parameter("wv_A", None)
            self.register_parameter("wv_B", None)

        self.set_update_phase("none")

    def _adapter_delta(self, which: str) -> torch.Tensor:
        if self.adapter_rank <= 0:
            raise RuntimeError("Adapter rank is zero")
        if which == "wu":
            return self.wu_B.matmul(self.wu_A)
        if which == "wv":
            return self.wv_B.matmul(self.wv_A)
        raise ValueError(f"Unknown adapter target: {which}")

    def set_update_phase(self, phase: str) -> None:
        phase = str(phase).lower()
        if self.adapter_rank <= 0:
            return
        wu_trainable = phase == "wu"
        wv_trainable = phase == "wv"
        self.wu_A.requires_grad_(wu_trainable)
        self.wu_B.requires_grad_(wu_trainable)
        self.wv_A.requires_grad_(wv_trainable)
        self.wv_B.requires_grad_(wv_trainable)

    @torch.no_grad()
    def merge_adapters(self, which: str) -> None:
        if self.adapter_rank <= 0:
            return
        if which == "wu":
            self.wu_base.add_(self._adapter_delta("wu"))
            self.wu_A.zero_()
            self.wu_B.zero_()
            return
        if which == "wv":
            self.wv_base.add_(self._adapter_delta("wv"))
            self.wv_A.zero_()
            self.wv_B.zero_()
            return
        raise ValueError(f"Unknown adapter target: {which}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp = x.to(dtype=torch.float32)
        parts = []
        if self.prefix_out > 0:
            parts.append(F.linear(x_fp, self.prefix_weight))
        wu = self.wu_base
        wv = self.wv_base
        if self.adapter_rank > 0:
            wu = wu + self.wu_B.matmul(self.wu_A)
            wv = wv + self.wv_B.matmul(self.wv_A)
        hidden = F.linear(x_fp, wv)
        parts.append(F.linear(hidden, wu))
        if self.suffix_out > 0:
            parts.append(F.linear(x_fp, self.suffix_weight))
        out = torch.cat(parts, dim=-1)
        if self.bias is not None:
            out = out + self.bias
        return out.to(dtype=x.dtype)


def rank_from_param_ratio(shape: torch.Size, param_ratio: float) -> int:
    out_features, in_features = int(shape[0]), int(shape[1])
    rank = int(param_ratio * out_features * in_features / max(1, out_features + in_features))
    return max(1, min(rank, min(out_features, in_features)))


def param_ratio_from_rank(shape: torch.Size, rank: int) -> float:
    out_features, in_features = int(shape[0]), int(shape[1])
    return float((out_features + in_features) * rank / max(1, out_features * in_features))


def build_variant_schedule(
    model,
    variant: str,
    fixed_rank: int | None = None,
    ratios_by_layer: Dict[int, float] | None = None,
) -> dict:
    per_layer = []
    total_params = 0.0
    compressed_params = 0.0
    for idx, layer in enumerate(model.backbone.layers):
        weight = get_inproj_x_weight(layer)
        shape = tuple(weight.shape)
        params = float(weight.numel())
        total_params += params
        if ratios_by_layer is not None:
            ratio = float(ratios_by_layer.get(idx, 1.0))
            rank = rank_from_param_ratio(weight.shape, ratio) if ratio < 1.0 else min(shape)
        elif fixed_rank is None:
            ratio = 1.0
            rank = min(shape)
        else:
            rank = min(int(fixed_rank), min(shape))
            ratio = param_ratio_from_rank(weight.shape, rank) if rank < min(shape) else 1.0
        compressed_params += params * ratio
        per_layer.append(
            {
                "layer": idx,
                "shape": list(shape),
                "param_ratio": ratio,
                "rank": int(rank),
                "compressed_params": params * ratio,
                "original_params": params,
            }
        )
    return {
        "variant": variant,
        "overall_param_ratio": compressed_params / max(1.0, total_params),
        "total_params": total_params,
        "compressed_params": compressed_params,
        "per_layer": per_layer,
    }


def save_variant_schedule(output_dir: str, schedule: dict) -> None:
    variant = schedule["variant"]
    json_path = os.path.join(output_dir, f"{variant}_schedule.json")
    csv_path = os.path.join(output_dir, f"{variant}_schedule.csv")
    with open(json_path, "w") as f:
        json.dump(schedule, f, indent=2)
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["layer", "shape", "rank", "param_ratio", "original_params", "compressed_params"])
        for row in schedule["per_layer"]:
            writer.writerow(
                [
                    row["layer"],
                    "x".join(str(x) for x in row["shape"]),
                    row["rank"],
                    f"{row['param_ratio']:.6f}",
                    int(row["original_params"]),
                    f"{row['compressed_params']:.1f}",
                ]
            )
        writer.writerow([])
        writer.writerow(["overall_param_ratio", f"{schedule['overall_param_ratio']:.6f}"])


@torch.no_grad()
def apply_inprojx_variant(
    model,
    variant: str,
    rank: int,
    alpha: float,
    act_scales: Dict[int, torch.Tensor] | None,
    whiteners: Dict[int, torch.Tensor] | None,
) -> None:
    for idx, layer in enumerate(model.backbone.layers):
        weight = get_inproj_x_weight(layer).detach()
        rmax = min(weight.shape)
        if rank >= rmax:
            continue

        if variant == "svd":
            approx = truncated_svd_reconstruct(weight, rank)
        elif variant == "asvd":
            if act_scales is None or idx not in act_scales:
                raise ValueError(f"Missing activation scale for layer {idx}")
            approx = asvd_reconstruct(weight, rank, act_scales[idx], alpha=alpha)
        elif variant == "svdllm":
            if whiteners is None or idx not in whiteners:
                raise ValueError(f"Missing whitener for layer {idx}")
            approx = svdllm_reconstruct(weight, rank, whiteners[idx])
        else:
            raise ValueError(f"Unsupported variant: {variant}")

        start, end = get_inproj_x_bounds(layer.mixer)
        layer.mixer.in_proj.weight[start:end].copy_(approx.to(device=weight.device, dtype=weight.dtype))


@torch.no_grad()
def install_svdllm_factorized_inprojx(
    model,
    *,
    ranks_by_layer: Dict[int, int],
    whiteners: Dict[int, torch.Tensor],
    base_weights: Dict[int, torch.Tensor],
    adapter_rank: int,
) -> List[SVDLLMFactorizedInProjXLinear]:
    modules: List[SVDLLMFactorizedInProjXLinear] = []
    for idx, layer in enumerate(model.backbone.layers):
        rank = int(ranks_by_layer.get(idx, min(base_weights[idx].shape)))
        if rank >= min(base_weights[idx].shape):
            continue
        start, end = get_inproj_x_bounds(layer.mixer)
        wu, wv = svdllm_factorize(
            base_weights[idx].to(device=layer.mixer.in_proj.weight.device, dtype=torch.float32),
            rank=rank,
            whitener=whiteners[idx],
        )
        full_weight = layer.mixer.in_proj.weight.detach()
        prefix_weight = full_weight[:start]
        suffix_weight = full_weight[end:]
        bias = None if layer.mixer.in_proj.bias is None else layer.mixer.in_proj.bias.detach()
        factorized = SVDLLMFactorizedInProjXLinear(
            prefix_weight=prefix_weight,
            wu=wu,
            wv=wv,
            suffix_weight=suffix_weight,
            bias=bias,
            adapter_rank=adapter_rank,
        )
        factorized = factorized.to(device=layer.mixer.in_proj.weight.device)
        layer.mixer.in_proj = factorized
        modules.append(factorized)
    return modules


def _causal_lm_loss(model, batch: torch.Tensor) -> torch.Tensor:
    x = batch[:, :-1]
    y = batch[:, 1:]
    logits = model(x).logits
    return F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        y.reshape(-1),
        reduction="mean",
    )


def run_svdllm_sequential_update(
    model,
    *,
    modules: List[SVDLLMFactorizedInProjXLinear],
    blocks_cpu: torch.Tensor,
    device: str,
    batch_size: int,
    lr: float,
    weight_decay: float,
    phases: tuple[str, ...] = ("wu", "wv"),
) -> None:
    if not modules or blocks_cpu.numel() == 0:
        return

    for param in model.parameters():
        param.requires_grad_(False)

    was_training = model.training
    model.train()
    n_blocks = blocks_cpu.size(0)

    for phase in phases:
        for module in modules:
            module.set_update_phase(phase)
        params = [param for param in model.parameters() if param.requires_grad]
        if not params:
            continue
        optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
        pbar = tqdm(range(0, n_blocks, batch_size), desc=f"SVD-LLM update {phase}", leave=False)
        for start in pbar:
            batch = blocks_cpu[start : start + batch_size].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = _causal_lm_loss(model, batch)
            loss.backward()
            optimizer.step()
            pbar.set_postfix(loss=f"{float(loss.item()):.4f}")
        for module in modules:
            module.merge_adapters(phase)
            module.set_update_phase("none")

    model.train(was_training)
    model.eval()


def get_outproj_weight(layer) -> torch.Tensor:
    return layer.mixer.out_proj.weight


@torch.no_grad()
def collect_outproj_abs_mean_scales(
    model,
    blocks_cpu: torch.Tensor,
    device: str,
    n_seqs: int,
    batch_size: int,
) -> Dict[int, torch.Tensor]:
    layer_sums: Dict[int, torch.Tensor] = {}
    layer_counts: Dict[int, int] = {}
    hooks = []

    def make_hook(layer_idx: int):
        def hook(_module, inputs, _output):
            x = inputs[0].detach()
            stat = x.abs().mean(dim=(0, 1)).to("cpu")
            if layer_idx not in layer_sums:
                layer_sums[layer_idx] = stat
                layer_counts[layer_idx] = 1
            else:
                layer_sums[layer_idx] += stat
                layer_counts[layer_idx] += 1
        return hook

    for idx, layer in enumerate(model.backbone.layers):
        hooks.append(layer.mixer.out_proj.register_forward_hook(make_hook(idx)))

    n_blocks = min(int(n_seqs), blocks_cpu.size(0))
    for start in range(0, n_blocks, batch_size):
        batch = blocks_cpu[start : start + batch_size].to(device, non_blocking=True)
        _ = model(batch[:, :-1]).logits

    for hook in hooks:
        hook.remove()

    return {idx: layer_sums[idx] / max(1, layer_counts[idx]) for idx in sorted(layer_sums)}


@torch.no_grad()
def collect_outproj_whiteners(
    model,
    blocks_cpu: torch.Tensor,
    device: str,
    n_seqs: int,
    batch_size: int,
    shrinkage: float = 0.0,
) -> Dict[int, torch.Tensor]:
    dim = model.backbone.layers[0].mixer.out_proj.in_features
    cov_sums: Dict[int, torch.Tensor] = {
        idx: torch.zeros((dim, dim), dtype=torch.float32)
        for idx, _ in enumerate(model.backbone.layers)
    }
    counts: Dict[int, int] = {idx: 0 for idx, _ in enumerate(model.backbone.layers)}
    hooks = []

    def make_hook(layer_idx: int):
        def hook(_module, inputs):
            x = inputs[0].detach().float()
            x2 = x.reshape(-1, x.shape[-1])
            cov_sums[layer_idx].add_(x2.transpose(0, 1).matmul(x2).cpu())
            counts[layer_idx] += x2.shape[0]
        return hook

    for idx, layer in enumerate(model.backbone.layers):
        hooks.append(layer.mixer.out_proj.register_forward_pre_hook(make_hook(idx)))

    n_blocks = min(int(n_seqs), blocks_cpu.size(0))
    for start in tqdm(range(0, n_blocks, batch_size), desc="Calib out_proj whitener", leave=False):
        batch = blocks_cpu[start : start + batch_size].to(device, non_blocking=True)
        _ = model(batch[:, :-1]).logits

    for hook in hooks:
        hook.remove()

    whiteners: Dict[int, torch.Tensor] = {}
    eye = torch.eye(dim, dtype=torch.float32)
    for idx in cov_sums:
        cov = cov_sums[idx] / max(1, counts[idx])
        cov = 0.5 * (cov + cov.transpose(0, 1))
        if shrinkage > 0.0:
            diag_cov = torch.diag(torch.diag(cov))
            cov = (1.0 - shrinkage) * cov + shrinkage * diag_cov
        jitter = 1e-6 * cov.diag().mean().clamp_min(1.0).item()
        whiteners[idx] = torch.linalg.cholesky(cov + jitter * eye)
    return whiteners


class SVDLLMFactorizedOutProjLinear(nn.Module):
    def __init__(
        self,
        wu: torch.Tensor,
        wv: torch.Tensor,
        bias: torch.Tensor | None,
        adapter_rank: int,
    ) -> None:
        super().__init__()
        self.out_features = int(wu.shape[0])
        self.rank = int(wu.shape[1])
        self.in_features = int(wv.shape[1])
        self.adapter_rank = max(0, min(int(adapter_rank), self.rank))
        self.wu_base = nn.Parameter(wu.detach().to(dtype=torch.float32), requires_grad=False)
        self.wv_base = nn.Parameter(wv.detach().to(dtype=torch.float32), requires_grad=False)
        if bias is None:
            self.register_parameter("bias", None)
        else:
            self.bias = nn.Parameter(bias.detach().to(dtype=torch.float32), requires_grad=False)
        if self.adapter_rank > 0:
            self.wu_A = nn.Parameter(torch.zeros((self.adapter_rank, self.rank), dtype=torch.float32))
            self.wu_B = nn.Parameter(torch.zeros((self.out_features, self.adapter_rank), dtype=torch.float32))
            self.wv_A = nn.Parameter(torch.zeros((self.adapter_rank, self.in_features), dtype=torch.float32))
            self.wv_B = nn.Parameter(torch.zeros((self.rank, self.adapter_rank), dtype=torch.float32))
            nn.init.kaiming_uniform_(self.wu_A, a=5**0.5)
            nn.init.kaiming_uniform_(self.wv_A, a=5**0.5)
        else:
            self.register_parameter("wu_A", None)
            self.register_parameter("wu_B", None)
            self.register_parameter("wv_A", None)
            self.register_parameter("wv_B", None)
        self.set_update_phase("none")

    def _adapter_delta(self, which: str) -> torch.Tensor:
        if self.adapter_rank <= 0:
            raise RuntimeError("Adapter rank is zero")
        if which == "wu":
            return self.wu_B.matmul(self.wu_A)
        if which == "wv":
            return self.wv_B.matmul(self.wv_A)
        raise ValueError(which)

    def set_update_phase(self, phase: str) -> None:
        phase = str(phase).lower()
        if self.adapter_rank <= 0:
            return
        wu_trainable = phase == "wu"
        wv_trainable = phase == "wv"
        self.wu_A.requires_grad_(wu_trainable)
        self.wu_B.requires_grad_(wu_trainable)
        self.wv_A.requires_grad_(wv_trainable)
        self.wv_B.requires_grad_(wv_trainable)

    @torch.no_grad()
    def merge_adapters(self, which: str) -> None:
        if self.adapter_rank <= 0:
            return
        if which == "wu":
            self.wu_base.add_(self._adapter_delta("wu"))
            self.wu_A.zero_()
            self.wu_B.zero_()
            return
        if which == "wv":
            self.wv_base.add_(self._adapter_delta("wv"))
            self.wv_A.zero_()
            self.wv_B.zero_()
            return
        raise ValueError(which)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp = x.to(dtype=torch.float32)
        wu = self.wu_base
        wv = self.wv_base
        if self.adapter_rank > 0:
            wu = wu + self.wu_B.matmul(self.wu_A)
            wv = wv + self.wv_B.matmul(self.wv_A)
        hidden = F.linear(x_fp, wv)
        out = F.linear(hidden, wu, self.bias)
        return out.to(dtype=x.dtype)


TARGET_KINDS = ("inprojx", "outproj")


def _target_unit_id(layer_idx: int, kind: str) -> int:
    return layer_idx * len(TARGET_KINDS) + TARGET_KINDS.index(kind)


def _parse_target_unit_id(unit_id: int) -> tuple[int, str]:
    layer_idx, kind_idx = divmod(int(unit_id), len(TARGET_KINDS))
    return layer_idx, TARGET_KINDS[kind_idx]


def get_target_weight(layer, kind: str) -> torch.Tensor:
    if kind == "inprojx":
        return get_inproj_x_weight(layer)
    if kind == "outproj":
        return get_outproj_weight(layer)
    raise ValueError(kind)


def enumerate_target_units(model) -> List[dict]:
    units = []
    for layer_idx, layer in enumerate(model.backbone.layers):
        for kind in TARGET_KINDS:
            weight = get_target_weight(layer, kind)
            units.append(
                {
                    "unit_id": _target_unit_id(layer_idx, kind),
                    "layer": layer_idx,
                    "kind": kind,
                    "shape": tuple(weight.shape),
                    "params": float(weight.numel()),
                }
            )
    return units


def _snapshot_combined_weights(model) -> Dict[int, torch.Tensor]:
    return {
        unit["unit_id"]: get_target_weight(model.backbone.layers[unit["layer"]], unit["kind"]).detach().to("cpu", dtype=torch.float16).clone()
        for unit in enumerate_target_units(model)
    }


@torch.no_grad()
def _restore_combined_weights(model, weight_cache: Dict[int, torch.Tensor]) -> None:
    for unit_id, weight in weight_cache.items():
        layer_idx, kind = _parse_target_unit_id(unit_id)
        layer = model.backbone.layers[layer_idx]
        if kind == "inprojx":
            start, end = get_inproj_x_bounds(layer.mixer)
            layer.mixer.in_proj.weight[start:end].copy_(
                weight.to(device=layer.mixer.in_proj.weight.device, dtype=layer.mixer.in_proj.weight.dtype)
            )
        else:
            layer.mixer.out_proj.weight.copy_(
                weight.to(device=layer.mixer.out_proj.weight.device, dtype=layer.mixer.out_proj.weight.dtype)
            )


@torch.no_grad()
def _apply_reconstruct_to_combined_targets(model, ratios_by_unit: Dict[int, float], reconstruct_fn) -> None:
    for unit in enumerate_target_units(model):
        ratio = ratios_by_unit.get(unit["unit_id"], 1.0)
        if ratio >= 1.0:
            continue
        layer = model.backbone.layers[unit["layer"]]
        weight = get_target_weight(layer, unit["kind"])
        rank = rank_from_param_ratio(weight.shape, ratio)
        approx = reconstruct_fn(unit["unit_id"], weight.detach(), rank)
        if unit["kind"] == "inprojx":
            start, end = get_inproj_x_bounds(layer.mixer)
            layer.mixer.in_proj.weight[start:end].copy_(approx.to(device=weight.device, dtype=weight.dtype))
        else:
            layer.mixer.out_proj.weight.copy_(approx.to(device=weight.device, dtype=weight.dtype))


def _combined_global_param_ratio(model, ratios_by_unit: Dict[int, float]) -> float:
    total = 0.0
    compressed = 0.0
    for unit in enumerate_target_units(model):
        total += unit["params"]
        compressed += unit["params"] * ratios_by_unit.get(unit["unit_id"], 1.0)
    return compressed / max(1.0, total)


def build_combined_variant_schedule(
    model,
    variant: str,
    fixed_rank: int | None = None,
    ratios_by_unit: Dict[int, float] | None = None,
) -> dict:
    per_target = []
    total_params = 0.0
    compressed_params = 0.0
    for unit in enumerate_target_units(model):
        shape = unit["shape"]
        params = unit["params"]
        total_params += params
        if ratios_by_unit is not None:
            ratio = float(ratios_by_unit.get(unit["unit_id"], 1.0))
            rank = rank_from_param_ratio(shape, ratio) if ratio < 1.0 else min(shape)
        elif fixed_rank is None:
            ratio = 1.0
            rank = min(shape)
        else:
            rank = min(int(fixed_rank), min(shape))
            ratio = param_ratio_from_rank(shape, rank) if rank < min(shape) else 1.0
        compressed_params += params * ratio
        per_target.append(
            {
                "unit_id": unit["unit_id"],
                "target": unit["kind"],
                "layer": unit["layer"],
                "shape": list(shape),
                "param_ratio": ratio,
                "rank": int(rank),
                "compressed_params": params * ratio,
                "original_params": params,
            }
        )
    return {
        "variant": variant,
        "overall_param_ratio": compressed_params / max(1.0, total_params),
        "total_params": total_params,
        "compressed_params": compressed_params,
        "per_target": per_target,
    }


def save_combined_variant_schedule(output_dir: str, schedule: dict) -> None:
    variant = schedule["variant"]
    json_path = os.path.join(output_dir, f"{variant}_schedule.json")
    csv_path = os.path.join(output_dir, f"{variant}_schedule.csv")
    with open(json_path, "w") as f:
        json.dump(schedule, f, indent=2)
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["unit_id", "target", "layer", "shape", "rank", "param_ratio", "original_params", "compressed_params"])
        for row in schedule["per_target"]:
            writer.writerow([
                row["unit_id"],
                row["target"],
                row["layer"],
                "x".join(str(x) for x in row["shape"]),
                row["rank"],
                f"{row['param_ratio']:.6f}",
                int(row["original_params"]),
                f"{row['compressed_params']:.1f}",
            ])
        writer.writerow([])
        writer.writerow(["overall_param_ratio", f"{schedule['overall_param_ratio']:.6f}"])


@torch.no_grad()
def calibrate_combined_layer_sensitivity(
    model,
    blocks_cpu: torch.Tensor,
    param_ratio_candidates: List[float],
    reconstruct_fn,
    device: str,
    batch_size: int,
    progress_desc: str,
    cache_path: str | None = None,
) -> Dict[int, Dict[float, float]]:
    normalized_candidates = _normalized_candidate_ratios(param_ratio_candidates)
    cached_sensitivity: Dict[int, Dict[float, float]] = {}
    cached_candidates: List[float] = []
    if cache_path and os.path.exists(cache_path):
        cached = torch.load(cache_path, map_location="cpu")
        if isinstance(cached, dict) and "metadata" in cached and "sensitivity" in cached:
            cached_candidates = _normalized_candidate_ratios(cached["metadata"].get("candidate_ratios", []))
            cached_sensitivity = {
                int(unit_id): {float(ratio): float(ppl) for ratio, ppl in values.items()}
                for unit_id, values in cached["sensitivity"].items()
            }
    base_weights = _snapshot_combined_weights(model)
    sensitivity = {unit["unit_id"]: dict(cached_sensitivity.get(unit["unit_id"], {})) for unit in enumerate_target_units(model)}
    missing = sum(1 for unit in enumerate_target_units(model) for ratio in param_ratio_candidates if float(ratio) not in sensitivity[unit["unit_id"]])
    if missing == 0:
        return sensitivity
    pbar = tqdm(total=missing, desc=progress_desc, leave=False)
    for unit in enumerate_target_units(model):
        layer = model.backbone.layers[unit["layer"]]
        for ratio in param_ratio_candidates:
            if float(ratio) in sensitivity[unit["unit_id"]]:
                continue
            _restore_combined_weights(model, base_weights)
            weight = get_target_weight(layer, unit["kind"])
            rank = rank_from_param_ratio(weight.shape, ratio)
            approx = reconstruct_fn(unit["unit_id"], weight.detach(), rank)
            if unit["kind"] == "inprojx":
                start, end = get_inproj_x_bounds(layer.mixer)
                layer.mixer.in_proj.weight[start:end].copy_(approx.to(device=weight.device, dtype=weight.dtype))
            else:
                layer.mixer.out_proj.weight.copy_(approx.to(device=weight.device, dtype=weight.dtype))
            ppl = evaluate_calibration_perplexity(model, blocks_cpu, device=device, batch_size=batch_size)
            sensitivity[unit["unit_id"]][float(ratio)] = float(ppl)
            pbar.update(1)
    pbar.close()
    _restore_combined_weights(model, base_weights)
    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        merged_candidates = sorted(set(cached_candidates + normalized_candidates))
        torch.save({"metadata": {"version": 1, "candidate_ratios": merged_candidates}, "sensitivity": sensitivity}, cache_path)
    return sensitivity


@torch.no_grad()
def search_combined_layer_ratios(
    model,
    blocks_cpu: torch.Tensor,
    sensitivity_dict: Dict[int, Dict[float, float]],
    reconstruct_fn,
    device: str,
    batch_size: int,
    param_ratio_target: float = -1.0,
    ppl_target: float = -1.0,
) -> Dict[int, float]:
    if param_ratio_target <= 0 and ppl_target <= 0:
        raise ValueError("Need either param_ratio_target > 0 or ppl_target > 0")
    base_weights = _snapshot_combined_weights(model)
    sensitivity_list = []
    for unit_id, values in sensitivity_dict.items():
        for ratio, ppl in values.items():
            if ratio >= 1.0:
                continue
            sensitivity_list.append((unit_id, float(ratio), float(ppl)))
    sorted_sensitivity = sorted(sensitivity_list, key=lambda x: -x[2])
    low = 0
    high = len(sorted_sensitivity) - 1
    best_ratios = {unit_id: 1.0 for unit_id in sensitivity_dict.keys()}
    best_overall_ratio = _combined_global_param_ratio(model, best_ratios)
    while low < high:
        mid = (low + high) // 2
        candidate = {unit_id: 1.0 for unit_id in sensitivity_dict.keys()}
        for unit_id, ratio, _ppl in sorted_sensitivity[mid:]:
            candidate[unit_id] = min(candidate[unit_id], ratio)
        if ppl_target > 0:
            _restore_combined_weights(model, base_weights)
            _apply_reconstruct_to_combined_targets(model, candidate, reconstruct_fn)
            ppl = evaluate_calibration_perplexity(model, blocks_cpu, device=device, batch_size=batch_size)
            if ppl < ppl_target:
                best_ratios = candidate
                best_overall_ratio = _combined_global_param_ratio(model, candidate)
                high = mid
            else:
                low = mid + 1
        else:
            ratio = _combined_global_param_ratio(model, candidate)
            if ratio > param_ratio_target:
                high = mid
                best_ratios = candidate
                best_overall_ratio = ratio
            else:
                low = mid + 1
    if low == high:
        final_candidate = {unit_id: 1.0 for unit_id in sensitivity_dict.keys()}
        for unit_id, ratio, _ppl in sorted_sensitivity[low:]:
            final_candidate[unit_id] = min(final_candidate[unit_id], ratio)
        final_overall_ratio = _combined_global_param_ratio(model, final_candidate)
        if ppl_target > 0:
            _restore_combined_weights(model, base_weights)
            _apply_reconstruct_to_combined_targets(model, final_candidate, reconstruct_fn)
            final_ppl = evaluate_calibration_perplexity(model, blocks_cpu, device=device, batch_size=batch_size)
            if final_ppl < ppl_target and final_overall_ratio < best_overall_ratio:
                best_ratios = final_candidate
        elif final_overall_ratio > param_ratio_target and final_overall_ratio < best_overall_ratio:
            best_ratios = final_candidate
    _restore_combined_weights(model, base_weights)
    return best_ratios


@torch.no_grad()
def apply_combined_layer_search(
    model,
    blocks_cpu: torch.Tensor,
    param_ratio_candidates: List[float],
    reconstruct_fn,
    device: str,
    batch_size: int,
    progress_desc: str,
    method_tag: str,
    sensitivity_cache_path: str | None = None,
    ratio_cache_path: str | None = None,
    param_ratio_target: float = 0.9,
    ppl_target: float = -1.0,
) -> Dict[int, float]:
    cached_ratios = _load_ratio_cache(
        ratio_cache_path,
        method_tag=method_tag,
        candidate_ratios=param_ratio_candidates,
        param_ratio_target=param_ratio_target,
        ppl_target=ppl_target,
    )
    if cached_ratios is not None:
        _apply_reconstruct_to_combined_targets(model, cached_ratios, reconstruct_fn)
        return cached_ratios
    sensitivity = calibrate_combined_layer_sensitivity(
        model=model,
        blocks_cpu=blocks_cpu,
        param_ratio_candidates=param_ratio_candidates,
        reconstruct_fn=reconstruct_fn,
        device=device,
        batch_size=batch_size,
        progress_desc=progress_desc,
        cache_path=sensitivity_cache_path,
    )
    ratios = search_combined_layer_ratios(
        model=model,
        blocks_cpu=blocks_cpu,
        sensitivity_dict=sensitivity,
        reconstruct_fn=reconstruct_fn,
        device=device,
        batch_size=batch_size,
        param_ratio_target=param_ratio_target,
        ppl_target=ppl_target,
    )
    _save_ratio_cache(
        ratio_cache_path,
        method_tag=method_tag,
        candidate_ratios=param_ratio_candidates,
        param_ratio_target=param_ratio_target,
        ppl_target=ppl_target,
        ratios=ratios,
    )
    _apply_reconstruct_to_combined_targets(model, ratios, reconstruct_fn)
    return ratios


@torch.no_grad()
def apply_combined_variant(
    model,
    variant: str,
    rank: int,
    alpha: float,
    act_scales: Dict[int, torch.Tensor] | None,
    whiteners: Dict[int, torch.Tensor] | None,
) -> None:
    for unit in enumerate_target_units(model):
        layer = model.backbone.layers[unit["layer"]]
        weight = get_target_weight(layer, unit["kind"]).detach()
        rmax = min(weight.shape)
        if rank >= rmax:
            continue
        if variant == "svd":
            approx = truncated_svd_reconstruct(weight, rank)
        elif variant == "asvd":
            approx = asvd_reconstruct(weight, rank, act_scales[unit["unit_id"]], alpha=alpha)
        elif variant == "svdllm":
            approx = svdllm_reconstruct(weight, rank, whiteners[unit["unit_id"]])
        else:
            raise ValueError(variant)
        if unit["kind"] == "inprojx":
            start, end = get_inproj_x_bounds(layer.mixer)
            layer.mixer.in_proj.weight[start:end].copy_(approx.to(device=weight.device, dtype=weight.dtype))
        else:
            layer.mixer.out_proj.weight.copy_(approx.to(device=weight.device, dtype=weight.dtype))


@torch.no_grad()
def install_svdllm_factorized_combined_targets(
    model,
    *,
    ranks_by_unit: Dict[int, int],
    whiteners: Dict[int, torch.Tensor],
    base_weights: Dict[int, torch.Tensor],
    adapter_rank: int,
) -> List[nn.Module]:
    modules: List[nn.Module] = []
    for layer_idx, layer in enumerate(model.backbone.layers):
        inprojx_unit = _target_unit_id(layer_idx, "inprojx")
        outproj_unit = _target_unit_id(layer_idx, "outproj")
        inproj_rank = int(ranks_by_unit.get(inprojx_unit, min(base_weights[inprojx_unit].shape)))
        if inproj_rank < min(base_weights[inprojx_unit].shape):
            start, end = get_inproj_x_bounds(layer.mixer)
            wu, wv = svdllm_factorize(
                base_weights[inprojx_unit].to(device=layer.mixer.in_proj.weight.device, dtype=torch.float32),
                rank=inproj_rank,
                whitener=whiteners[inprojx_unit],
            )
            full_weight = layer.mixer.in_proj.weight.detach()
            factorized = SVDLLMFactorizedInProjXLinear(
                prefix_weight=full_weight[:start],
                wu=wu,
                wv=wv,
                suffix_weight=full_weight[end:],
                bias=None if layer.mixer.in_proj.bias is None else layer.mixer.in_proj.bias.detach(),
                adapter_rank=adapter_rank,
            ).to(device=layer.mixer.in_proj.weight.device)
            layer.mixer.in_proj = factorized
            modules.append(factorized)
        outproj_rank = int(ranks_by_unit.get(outproj_unit, min(base_weights[outproj_unit].shape)))
        if outproj_rank < min(base_weights[outproj_unit].shape):
            out_layer = layer.mixer.out_proj
            wu, wv = svdllm_factorize(
                base_weights[outproj_unit].to(device=out_layer.weight.device, dtype=torch.float32),
                rank=outproj_rank,
                whitener=whiteners[outproj_unit],
            )
            factorized = SVDLLMFactorizedOutProjLinear(
                wu=wu,
                wv=wv,
                bias=None if out_layer.bias is None else out_layer.bias.detach(),
                adapter_rank=adapter_rank,
            ).to(device=out_layer.weight.device)
            layer.mixer.out_proj = factorized
            modules.append(factorized)
    return modules


@register_model("mamba_ssm_inprojx_compare")
class InProjXCompareMambaWrapper(MambaLMWrapper):
    def __init__(
        self,
        pretrained: str = "state-spaces/mamba2-130m",
        tokenizer: str = "EleutherAI/gpt-neox-20b",
        dtype: str = "float16",
        variant: str = "baseline",
        rank: int = 256,
        alpha: float = 0.5,
        svd_search_param_ratio_target: float = 0.9,
        svd_search_ppl_target: float = -1.0,
        svd_search_ppl_delta_percent: float = -1.0,
        svd_search_candidates: str = "0.4,0.5,0.6,0.7,0.8,0.9",
        asvd_search_param_ratio_target: float = 0.9,
        asvd_search_ppl_target: float = -1.0,
        asvd_search_ppl_delta_percent: float = -1.0,
        asvd_search_candidates: str = "0.4,0.5,0.6,0.7,0.8,0.9",
        svdllm_search_param_ratio_target: float = 0.9,
        svdllm_search_ppl_target: float = -1.0,
        svdllm_search_ppl_delta_percent: float = -1.0,
        svdllm_search_candidates: str = "0.4,0.5,0.6,0.7,0.8,0.9",
        calib_dataset: str = "wikitext",
        calib_dataset_config: str = "wikitext-2-raw-v1",
        calib_split: str = "validation",
        calib_seq_len: int = 2048,
        calib_n_seqs: int = 32,
        calib_batch_size: int = 4,
        calib_max_tokens: int | None = 200000,
        svdllm_shrinkage: float = 0.0,
        svdllm_update_dataset: str = "wikitext",
        svdllm_update_dataset_config: str = "wikitext-2-raw-v1",
        svdllm_update_split: str = "train",
        svdllm_update_seq_len: int = 2048,
        svdllm_update_n_seqs: int = 256,
        svdllm_update_batch_size: int = 2,
        svdllm_update_max_tokens: int | None = 400000,
        svdllm_update_lr: float = 1e-3,
        svdllm_update_weight_decay: float = 0.0,
        svdllm_update_adapter_rank: int = 16,
        cache_dir: str = "./eval_cache",
        schedule_output_dir: str | None = None,
        **kwargs,
    ) -> None:
        super().__init__(
            pretrained=pretrained,
            tokenizer=tokenizer,
            dtype=dtype,
            **kwargs,
        )
        self._model.eval()
        self.variant_schedule = build_variant_schedule(self._model, variant="baseline")

        variant = str(variant).lower()
        if variant == "baseline":
            if schedule_output_dir:
                os.makedirs(schedule_output_dir, exist_ok=True)
                save_variant_schedule(schedule_output_dir, self.variant_schedule)
            return

        disable_mamba2_mem_eff_path(self._model)

        act_scales = None
        whiteners = None
        blocks = None
        factor_modules: List[SVDLLMFactorizedInProjXLinear] = []
        original_inprojx_weights = _snapshot_inprojx_weights(self._model)
        if variant in {
            "svd_search_param",
            "svd_search_ppl",
            "asvd",
            "asvd_search_param",
            "asvd_search_ppl",
            "svdllm",
            "svdllm_search_param",
            "svdllm_search_ppl",
        }:
            ids = load_or_build_ids(
                cache_dir=cache_dir,
                dataset_id=calib_dataset,
                dataset_config=calib_dataset_config,
                split=calib_split,
                tokenizer=self.tokenizer,
            )
            blocks = load_or_build_blocks(
                cache_dir=cache_dir,
                dataset_id=calib_dataset,
                dataset_config=calib_dataset_config,
                split=calib_split,
                ids_1d=ids,
                seq_len=int(calib_seq_len),
                max_tokens=calib_max_tokens,
            )
            if variant in {"asvd", "asvd_search_param", "asvd_search_ppl"}:
                act_scales = collect_inprojx_abs_mean_scales(
                    model=self._model,
                    blocks_cpu=blocks,
                    device=str(self.device),
                    n_seqs=int(calib_n_seqs),
                    batch_size=int(calib_batch_size),
                )
            elif variant in {"svdllm", "svdllm_search_param", "svdllm_search_ppl"}:
                whiteners = collect_inprojx_whiteners(
                    model=self._model,
                    blocks_cpu=blocks,
                    device=str(self.device),
                    n_seqs=int(calib_n_seqs),
                    batch_size=int(calib_batch_size),
                    shrinkage=float(svdllm_shrinkage),
                )

        baseline_calib_ppl = None
        if blocks is not None:
            if variant == "svd_search_ppl" and svd_search_ppl_target <= 0 and svd_search_ppl_delta_percent > 0:
                baseline_calib_ppl = evaluate_calibration_perplexity(
                    self._model, blocks, str(self.device), int(calib_batch_size)
                )
                svd_search_ppl_target = baseline_calib_ppl * (1.0 + float(svd_search_ppl_delta_percent) / 100.0)
            if variant == "asvd_search_ppl" and asvd_search_ppl_target <= 0 and asvd_search_ppl_delta_percent > 0:
                baseline_calib_ppl = evaluate_calibration_perplexity(
                    self._model, blocks, str(self.device), int(calib_batch_size)
                )
                asvd_search_ppl_target = baseline_calib_ppl * (1.0 + float(asvd_search_ppl_delta_percent) / 100.0)
            if variant == "svdllm_search_ppl" and svdllm_search_ppl_target <= 0 and svdllm_search_ppl_delta_percent > 0:
                if baseline_calib_ppl is None:
                    baseline_calib_ppl = evaluate_calibration_perplexity(
                        self._model, blocks, str(self.device), int(calib_batch_size)
                    )
                svdllm_search_ppl_target = baseline_calib_ppl * (1.0 + float(svdllm_search_ppl_delta_percent) / 100.0)

        if variant == "svd_search_ppl" and svd_search_ppl_target <= 0:
            raise ValueError(
                "svd_search_ppl requires either --svd-search-ppl-target > 0 "
                "or --svd-search-ppl-delta-percent > 0"
            )
        if variant == "asvd_search_ppl" and asvd_search_ppl_target <= 0:
            raise ValueError(
                "asvd_search_ppl requires either --asvd-search-ppl-target > 0 "
                "or --asvd-search-ppl-delta-percent > 0"
            )
        if variant == "svdllm_search_ppl" and svdllm_search_ppl_target <= 0:
            raise ValueError(
                "svdllm_search_ppl requires either --svdllm-search-ppl-target > 0 "
                "or --svdllm-search-ppl-delta-percent > 0"
            )

        if variant in {"svd_search_param", "svd_search_ppl"}:
            candidate_ratios = [float(x.strip()) for x in str(svd_search_candidates).split(",") if x.strip()]
            candidate_tag = "-".join(f"{ratio:.2f}" for ratio in candidate_ratios)
            self.svd_layer_ratios = apply_svd_layer_search(
                model=self._model,
                blocks_cpu=blocks,
                param_ratio_candidates=candidate_ratios,
                device=str(self.device),
                batch_size=int(calib_batch_size),
                sensitivity_cache_path=os.path.join(
                    cache_dir,
                    f"{pretrained.replace('/', '__')}_inprojx_svd_search_n{calib_n_seqs}_cand{candidate_tag}.pt",
                ),
                ratio_cache_path=os.path.join(
                    cache_dir,
                    (
                        f"{pretrained.replace('/', '__')}_inprojx_svd_search_n{calib_n_seqs}_cand{candidate_tag}"
                        f"_pr{svd_search_param_ratio_target:.6f}_ppl{svd_search_ppl_target:.6f}_ratios.pt"
                    ),
                ),
                param_ratio_target=float(svd_search_param_ratio_target) if variant == "svd_search_param" else -1.0,
                ppl_target=float(svd_search_ppl_target) if variant == "svd_search_ppl" else -1.0,
            )
            self.variant_schedule = build_variant_schedule(self._model, variant=variant, ratios_by_layer=self.svd_layer_ratios)
        elif variant in {"asvd_search_param", "asvd_search_ppl"}:
            candidate_ratios = [float(x.strip()) for x in str(asvd_search_candidates).split(",") if x.strip()]
            candidate_tag = "-".join(f"{ratio:.2f}" for ratio in candidate_ratios)
            self.asvd_layer_ratios = apply_asvd_layer_search(
                model=self._model,
                blocks_cpu=blocks,
                act_scales=act_scales,
                alpha=float(alpha),
                param_ratio_candidates=candidate_ratios,
                device=str(self.device),
                batch_size=int(calib_batch_size),
                sensitivity_cache_path=os.path.join(
                    cache_dir,
                    f"{pretrained.replace('/', '__')}_inprojx_asvd_search_alpha{alpha}_n{calib_n_seqs}_cand{candidate_tag}.pt",
                ),
                ratio_cache_path=os.path.join(
                    cache_dir,
                    (
                        f"{pretrained.replace('/', '__')}_inprojx_asvd_search_alpha{alpha}_n{calib_n_seqs}_cand{candidate_tag}"
                        f"_pr{asvd_search_param_ratio_target:.6f}_ppl{asvd_search_ppl_target:.6f}_ratios.pt"
                    ),
                ),
                param_ratio_target=float(asvd_search_param_ratio_target) if variant == "asvd_search_param" else -1.0,
                ppl_target=float(asvd_search_ppl_target) if variant == "asvd_search_ppl" else -1.0,
            )
            self.variant_schedule = build_variant_schedule(self._model, variant=variant, ratios_by_layer=self.asvd_layer_ratios)
        elif variant in {"svdllm_search_param", "svdllm_search_ppl"}:
            candidate_ratios = [float(x.strip()) for x in str(svdllm_search_candidates).split(",") if x.strip()]
            candidate_tag = "-".join(f"{ratio:.2f}" for ratio in candidate_ratios)
            self.svdllm_layer_ratios = apply_svdllm_layer_search(
                model=self._model,
                blocks_cpu=blocks,
                whiteners=whiteners,
                param_ratio_candidates=candidate_ratios,
                device=str(self.device),
                batch_size=int(calib_batch_size),
                sensitivity_cache_path=os.path.join(
                    cache_dir,
                    f"{pretrained.replace('/', '__')}_inprojx_svdllm_search_n{calib_n_seqs}_sh{svdllm_shrinkage}_cand{candidate_tag}.pt",
                ),
                ratio_cache_path=os.path.join(
                    cache_dir,
                    (
                        f"{pretrained.replace('/', '__')}_inprojx_svdllm_search_n{calib_n_seqs}_sh{svdllm_shrinkage}_cand{candidate_tag}"
                        f"_pr{svdllm_search_param_ratio_target:.6f}_ppl{svdllm_search_ppl_target:.6f}_ratios.pt"
                    ),
                ),
                param_ratio_target=float(svdllm_search_param_ratio_target) if variant == "svdllm_search_param" else -1.0,
                ppl_target=float(svdllm_search_ppl_target) if variant == "svdllm_search_ppl" else -1.0,
            )
            self.variant_schedule = build_variant_schedule(self._model, variant=variant, ratios_by_layer=self.svdllm_layer_ratios)
            factor_modules = install_svdllm_factorized_inprojx(
                self._model,
                ranks_by_layer={
                    idx: rank_from_param_ratio(original_inprojx_weights[idx].shape, ratio)
                    for idx, ratio in self.svdllm_layer_ratios.items()
                    if ratio < 1.0
                },
                whiteners=whiteners,
                base_weights=original_inprojx_weights,
                adapter_rank=int(svdllm_update_adapter_rank),
            )
        else:
            if variant == "svdllm":
                self.variant_schedule = build_variant_schedule(self._model, variant=variant, fixed_rank=int(rank))
                factor_modules = install_svdllm_factorized_inprojx(
                    self._model,
                    ranks_by_layer={
                        idx: min(int(rank), min(weight.shape))
                        for idx, weight in original_inprojx_weights.items()
                        if int(rank) < min(weight.shape)
                    },
                    whiteners=whiteners,
                    base_weights=original_inprojx_weights,
                    adapter_rank=int(svdllm_update_adapter_rank),
                )
            else:
                apply_inprojx_variant(
                    model=self._model,
                    variant=variant,
                    rank=int(rank),
                    alpha=float(alpha),
                    act_scales=act_scales,
                    whiteners=whiteners,
                )
                self.variant_schedule = build_variant_schedule(
                    self._model,
                    variant=variant,
                    fixed_rank=None if variant == "baseline" else int(rank),
                )
        if variant in {"svdllm", "svdllm_search_param", "svdllm_search_ppl"} and int(svdllm_update_n_seqs) > 0:
            update_ids = load_or_build_ids(
                cache_dir=cache_dir,
                dataset_id=svdllm_update_dataset,
                dataset_config=svdllm_update_dataset_config,
                split=svdllm_update_split,
                tokenizer=self.tokenizer,
            )
            update_blocks = load_or_build_blocks(
                cache_dir=cache_dir,
                dataset_id=svdllm_update_dataset,
                dataset_config=svdllm_update_dataset_config,
                split=svdllm_update_split,
                ids_1d=update_ids,
                seq_len=int(svdllm_update_seq_len),
                max_tokens=svdllm_update_max_tokens,
            )[: int(svdllm_update_n_seqs)]
            run_svdllm_sequential_update(
                self._model,
                modules=factor_modules,
                blocks_cpu=update_blocks,
                device=str(self.device),
                batch_size=int(svdllm_update_batch_size),
                lr=float(svdllm_update_lr),
                weight_decay=float(svdllm_update_weight_decay),
            )
        if schedule_output_dir:
            os.makedirs(schedule_output_dir, exist_ok=True)
            save_variant_schedule(schedule_output_dir, self.variant_schedule)
        self._model.eval()


@register_model("mamba_ssm_inprojx_outproj_compare")
class InProjXOutProjCompareMambaWrapper(MambaLMWrapper):
    def __init__(
        self,
        pretrained: str = "state-spaces/mamba2-130m",
        tokenizer: str = "EleutherAI/gpt-neox-20b",
        dtype: str = "float16",
        variant: str = "baseline",
        rank: int = 256,
        alpha: float = 0.5,
        svd_search_param_ratio_target: float = 0.9,
        svd_search_ppl_target: float = -1.0,
        svd_search_ppl_delta_percent: float = -1.0,
        svd_search_candidates: str = "0.4,0.5,0.6,0.7,0.8,0.9",
        asvd_search_param_ratio_target: float = 0.9,
        asvd_search_ppl_target: float = -1.0,
        asvd_search_ppl_delta_percent: float = -1.0,
        asvd_search_candidates: str = "0.4,0.5,0.6,0.7,0.8,0.9",
        svdllm_search_param_ratio_target: float = 0.9,
        svdllm_search_ppl_target: float = -1.0,
        svdllm_search_ppl_delta_percent: float = -1.0,
        svdllm_search_candidates: str = "0.4,0.5,0.6,0.7,0.8,0.9",
        calib_dataset: str = "wikitext",
        calib_dataset_config: str = "wikitext-2-raw-v1",
        calib_split: str = "validation",
        calib_seq_len: int = 2048,
        calib_n_seqs: int = 32,
        calib_batch_size: int = 4,
        calib_max_tokens: int | None = 200000,
        svdllm_shrinkage: float = 0.0,
        svdllm_update_dataset: str = "wikitext",
        svdllm_update_dataset_config: str = "wikitext-2-raw-v1",
        svdllm_update_split: str = "train",
        svdllm_update_seq_len: int = 2048,
        svdllm_update_n_seqs: int = 256,
        svdllm_update_batch_size: int = 2,
        svdllm_update_max_tokens: int | None = 400000,
        svdllm_update_lr: float = 1e-3,
        svdllm_update_weight_decay: float = 0.0,
        svdllm_update_adapter_rank: int = 16,
        cache_dir: str = "./eval_cache",
        schedule_output_dir: str | None = None,
        **kwargs,
    ) -> None:
        super().__init__(pretrained=pretrained, tokenizer=tokenizer, dtype=dtype, **kwargs)
        self._model.eval()
        self.variant_schedule = build_combined_variant_schedule(self._model, variant="baseline")

        variant = str(variant).lower()
        if variant == "baseline":
            if schedule_output_dir:
                os.makedirs(schedule_output_dir, exist_ok=True)
                save_combined_variant_schedule(schedule_output_dir, self.variant_schedule)
            return

        disable_mamba2_mem_eff_path(self._model)

        act_scales: Dict[int, torch.Tensor] | None = None
        whiteners: Dict[int, torch.Tensor] | None = None
        factor_modules: List[nn.Module] = []
        blocks = None
        original_weights = _snapshot_combined_weights(self._model)

        if variant in {
            "svd_search_param",
            "svd_search_ppl",
            "asvd",
            "asvd_search_param",
            "asvd_search_ppl",
            "svdllm",
            "svdllm_search_param",
            "svdllm_search_ppl",
        }:
            ids = load_or_build_ids(
                cache_dir=cache_dir,
                dataset_id=calib_dataset,
                dataset_config=calib_dataset_config,
                split=calib_split,
                tokenizer=self.tokenizer,
            )
            blocks = load_or_build_blocks(
                cache_dir=cache_dir,
                dataset_id=calib_dataset,
                dataset_config=calib_dataset_config,
                split=calib_split,
                ids_1d=ids,
                seq_len=int(calib_seq_len),
                max_tokens=calib_max_tokens,
            )
            if variant in {"asvd", "asvd_search_param", "asvd_search_ppl"}:
                inproj_scales = collect_inprojx_abs_mean_scales(
                    model=self._model,
                    blocks_cpu=blocks,
                    device=str(self.device),
                    n_seqs=int(calib_n_seqs),
                    batch_size=int(calib_batch_size),
                )
                outproj_scales = collect_outproj_abs_mean_scales(
                    model=self._model,
                    blocks_cpu=blocks,
                    device=str(self.device),
                    n_seqs=int(calib_n_seqs),
                    batch_size=int(calib_batch_size),
                )
                act_scales = {}
                for idx, value in inproj_scales.items():
                    act_scales[_target_unit_id(idx, "inprojx")] = value
                for idx, value in outproj_scales.items():
                    act_scales[_target_unit_id(idx, "outproj")] = value
            elif variant in {"svdllm", "svdllm_search_param", "svdllm_search_ppl"}:
                inproj_whiteners = collect_inprojx_whiteners(
                    model=self._model,
                    blocks_cpu=blocks,
                    device=str(self.device),
                    n_seqs=int(calib_n_seqs),
                    batch_size=int(calib_batch_size),
                    shrinkage=float(svdllm_shrinkage),
                )
                outproj_whiteners = collect_outproj_whiteners(
                    model=self._model,
                    blocks_cpu=blocks,
                    device=str(self.device),
                    n_seqs=int(calib_n_seqs),
                    batch_size=int(calib_batch_size),
                    shrinkage=float(svdllm_shrinkage),
                )
                whiteners = {}
                for idx, value in inproj_whiteners.items():
                    whiteners[_target_unit_id(idx, "inprojx")] = value
                for idx, value in outproj_whiteners.items():
                    whiteners[_target_unit_id(idx, "outproj")] = value

        baseline_calib_ppl = None
        if blocks is not None:
            if variant == "svd_search_ppl" and svd_search_ppl_target <= 0 and svd_search_ppl_delta_percent > 0:
                baseline_calib_ppl = evaluate_calibration_perplexity(self._model, blocks, str(self.device), int(calib_batch_size))
                svd_search_ppl_target = baseline_calib_ppl * (1.0 + float(svd_search_ppl_delta_percent) / 100.0)
            if variant == "asvd_search_ppl" and asvd_search_ppl_target <= 0 and asvd_search_ppl_delta_percent > 0:
                baseline_calib_ppl = evaluate_calibration_perplexity(self._model, blocks, str(self.device), int(calib_batch_size))
                asvd_search_ppl_target = baseline_calib_ppl * (1.0 + float(asvd_search_ppl_delta_percent) / 100.0)
            if variant == "svdllm_search_ppl" and svdllm_search_ppl_target <= 0 and svdllm_search_ppl_delta_percent > 0:
                if baseline_calib_ppl is None:
                    baseline_calib_ppl = evaluate_calibration_perplexity(self._model, blocks, str(self.device), int(calib_batch_size))
                svdllm_search_ppl_target = baseline_calib_ppl * (1.0 + float(svdllm_search_ppl_delta_percent) / 100.0)

        if variant == "svd_search_ppl" and svd_search_ppl_target <= 0:
            raise ValueError("svd_search_ppl requires either --svd-search-ppl-target > 0 or --svd-search-ppl-delta-percent > 0")
        if variant == "asvd_search_ppl" and asvd_search_ppl_target <= 0:
            raise ValueError("asvd_search_ppl requires either --asvd-search-ppl-target > 0 or --asvd-search-ppl-delta-percent > 0")
        if variant == "svdllm_search_ppl" and svdllm_search_ppl_target <= 0:
            raise ValueError("svdllm_search_ppl requires either --svdllm-search-ppl-target > 0 or --svdllm-search-ppl-delta-percent > 0")

        if variant in {"svd_search_param", "svd_search_ppl"}:
            candidate_ratios = [float(x.strip()) for x in str(svd_search_candidates).split(",") if x.strip()]
            candidate_tag = "-".join(f"{ratio:.2f}" for ratio in candidate_ratios)
            self.svd_unit_ratios = apply_combined_layer_search(
                model=self._model,
                blocks_cpu=blocks,
                param_ratio_candidates=candidate_ratios,
                reconstruct_fn=lambda _uid, weight, rank: truncated_svd_reconstruct(weight, rank),
                device=str(self.device),
                batch_size=int(calib_batch_size),
                progress_desc="SVD combined sensitivity",
                method_tag="svd_inprojx_outproj",
                sensitivity_cache_path=os.path.join(
                    cache_dir,
                    f"{pretrained.replace('/', '__')}_inprojx_outproj_svd_search_n{calib_n_seqs}_cand{candidate_tag}.pt",
                ),
                ratio_cache_path=os.path.join(
                    cache_dir,
                    (
                        f"{pretrained.replace('/', '__')}_inprojx_outproj_svd_search_n{calib_n_seqs}_cand{candidate_tag}"
                        f"_pr{svd_search_param_ratio_target:.6f}_ppl{svd_search_ppl_target:.6f}_ratios.pt"
                    ),
                ),
                param_ratio_target=float(svd_search_param_ratio_target) if variant == "svd_search_param" else -1.0,
                ppl_target=float(svd_search_ppl_target) if variant == "svd_search_ppl" else -1.0,
            )
            self.variant_schedule = build_combined_variant_schedule(self._model, variant=variant, ratios_by_unit=self.svd_unit_ratios)
        elif variant in {"asvd_search_param", "asvd_search_ppl"}:
            candidate_ratios = [float(x.strip()) for x in str(asvd_search_candidates).split(",") if x.strip()]
            candidate_tag = "-".join(f"{ratio:.2f}" for ratio in candidate_ratios)
            self.asvd_unit_ratios = apply_combined_layer_search(
                model=self._model,
                blocks_cpu=blocks,
                param_ratio_candidates=candidate_ratios,
                reconstruct_fn=lambda uid, weight, rank: asvd_reconstruct(weight, rank, act_scales[uid], float(alpha)),
                device=str(self.device),
                batch_size=int(calib_batch_size),
                progress_desc="ASVD combined sensitivity",
                method_tag=f"asvd_inprojx_outproj_alpha_{float(alpha):.8f}",
                sensitivity_cache_path=os.path.join(
                    cache_dir,
                    f"{pretrained.replace('/', '__')}_inprojx_outproj_asvd_search_alpha{alpha}_n{calib_n_seqs}_cand{candidate_tag}.pt",
                ),
                ratio_cache_path=os.path.join(
                    cache_dir,
                    (
                        f"{pretrained.replace('/', '__')}_inprojx_outproj_asvd_search_alpha{alpha}_n{calib_n_seqs}_cand{candidate_tag}"
                        f"_pr{asvd_search_param_ratio_target:.6f}_ppl{asvd_search_ppl_target:.6f}_ratios.pt"
                    ),
                ),
                param_ratio_target=float(asvd_search_param_ratio_target) if variant == "asvd_search_param" else -1.0,
                ppl_target=float(asvd_search_ppl_target) if variant == "asvd_search_ppl" else -1.0,
            )
            self.variant_schedule = build_combined_variant_schedule(self._model, variant=variant, ratios_by_unit=self.asvd_unit_ratios)
        elif variant in {"svdllm_search_param", "svdllm_search_ppl"}:
            candidate_ratios = [float(x.strip()) for x in str(svdllm_search_candidates).split(",") if x.strip()]
            candidate_tag = "-".join(f"{ratio:.2f}" for ratio in candidate_ratios)
            self.svdllm_unit_ratios = apply_combined_layer_search(
                model=self._model,
                blocks_cpu=blocks,
                param_ratio_candidates=candidate_ratios,
                reconstruct_fn=lambda uid, weight, rank: svdllm_reconstruct(weight, rank, whiteners[uid]),
                device=str(self.device),
                batch_size=int(calib_batch_size),
                progress_desc="SVD-LLM combined sensitivity",
                method_tag="svdllm_inprojx_outproj",
                sensitivity_cache_path=os.path.join(
                    cache_dir,
                    f"{pretrained.replace('/', '__')}_inprojx_outproj_svdllm_search_n{calib_n_seqs}_sh{svdllm_shrinkage}_cand{candidate_tag}.pt",
                ),
                ratio_cache_path=os.path.join(
                    cache_dir,
                    (
                        f"{pretrained.replace('/', '__')}_inprojx_outproj_svdllm_search_n{calib_n_seqs}_sh{svdllm_shrinkage}_cand{candidate_tag}"
                        f"_pr{svdllm_search_param_ratio_target:.6f}_ppl{svdllm_search_ppl_target:.6f}_ratios.pt"
                    ),
                ),
                param_ratio_target=float(svdllm_search_param_ratio_target) if variant == "svdllm_search_param" else -1.0,
                ppl_target=float(svdllm_search_ppl_target) if variant == "svdllm_search_ppl" else -1.0,
            )
            self.variant_schedule = build_combined_variant_schedule(self._model, variant=variant, ratios_by_unit=self.svdllm_unit_ratios)
            factor_modules = install_svdllm_factorized_combined_targets(
                self._model,
                ranks_by_unit={
                    unit_id: rank_from_param_ratio(original_weights[unit_id].shape, ratio)
                    for unit_id, ratio in self.svdllm_unit_ratios.items()
                    if ratio < 1.0
                },
                whiteners=whiteners,
                base_weights=original_weights,
                adapter_rank=int(svdllm_update_adapter_rank),
            )
        else:
            if variant == "svdllm":
                self.variant_schedule = build_combined_variant_schedule(self._model, variant=variant, fixed_rank=int(rank))
                factor_modules = install_svdllm_factorized_combined_targets(
                    self._model,
                    ranks_by_unit={
                        unit_id: min(int(rank), min(weight.shape))
                        for unit_id, weight in original_weights.items()
                        if int(rank) < min(weight.shape)
                    },
                    whiteners=whiteners,
                    base_weights=original_weights,
                    adapter_rank=int(svdllm_update_adapter_rank),
                )
            else:
                apply_combined_variant(
                    model=self._model,
                    variant=variant,
                    rank=int(rank),
                    alpha=float(alpha),
                    act_scales=act_scales,
                    whiteners=whiteners,
                )
                self.variant_schedule = build_combined_variant_schedule(self._model, variant=variant, fixed_rank=None if variant == "baseline" else int(rank))

        if variant in {"svdllm", "svdllm_search_param", "svdllm_search_ppl"} and int(svdllm_update_n_seqs) > 0:
            update_ids = load_or_build_ids(
                cache_dir=cache_dir,
                dataset_id=svdllm_update_dataset,
                dataset_config=svdllm_update_dataset_config,
                split=svdllm_update_split,
                tokenizer=self.tokenizer,
            )
            update_blocks = load_or_build_blocks(
                cache_dir=cache_dir,
                dataset_id=svdllm_update_dataset,
                dataset_config=svdllm_update_dataset_config,
                split=svdllm_update_split,
                ids_1d=update_ids,
                seq_len=int(svdllm_update_seq_len),
                max_tokens=svdllm_update_max_tokens,
            )[: int(svdllm_update_n_seqs)]
            run_svdllm_sequential_update(
                self._model,
                modules=factor_modules,
                blocks_cpu=update_blocks,
                device=str(self.device),
                batch_size=int(svdllm_update_batch_size),
                lr=float(svdllm_update_lr),
                weight_decay=float(svdllm_update_weight_decay),
            )

        if schedule_output_dir:
            os.makedirs(schedule_output_dir, exist_ok=True)
            save_combined_variant_schedule(schedule_output_dir, self.variant_schedule)
        self._model.eval()


def choose_primary_metric(task_result: Dict[str, float]) -> tuple[str, float]:
    metric_order = [
        "word_perplexity,none",
        "byte_perplexity,none",
        "bits_per_byte,none",
        "acc_norm,none",
        "acc,none",
        "exact_match,none",
        "perplexity,none",
    ]
    for key in metric_order:
        if key in task_result:
            return key, float(task_result[key])

    for key, value in task_result.items():
        if key.endswith(",none") and isinstance(value, (int, float)):
            return key, float(value)
    raise ValueError(f"Could not find a primary metric in: {list(task_result)}")


@torch.inference_mode()
def evaluate_calibration_perplexity(model, blocks_cpu: torch.Tensor, device: str, batch_size: int) -> float:
    total_nll = 0.0
    total_tok = 0
    n_blocks = blocks_cpu.size(0)
    for start in range(0, n_blocks, batch_size):
        batch = blocks_cpu[start : start + batch_size].to(device, non_blocking=True)
        x = batch[:, :-1]
        y = batch[:, 1:]
        logits = model(x).logits
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            y.reshape(-1),
            reduction="sum",
        )
        total_nll += float(loss.item())
        total_tok += int(y.numel())
    return float(torch.exp(torch.tensor(total_nll / max(1, total_tok))).item())


def run_variant(
    *,
    pretrained: str,
    variant: str,
    tasks: List[str],
    rank: int,
    alpha: float,
    batch_size: int,
    limit: int | float | None,
    device: str | None,
    output_dir: Path,
    num_fewshot: int,
    bootstrap_iters: int,
    calib_n_seqs: int,
    calib_batch_size: int,
    svdllm_shrinkage: float,
    svd_search_param_ratio_target: float,
    svd_search_ppl_target: float,
    svd_search_ppl_delta_percent: float,
    svd_search_candidates: str,
    asvd_search_param_ratio_target: float,
    asvd_search_ppl_target: float,
    asvd_search_ppl_delta_percent: float,
    asvd_search_candidates: str,
    svdllm_search_param_ratio_target: float,
    svdllm_search_ppl_target: float,
    svdllm_search_ppl_delta_percent: float,
    svdllm_search_candidates: str,
    svdllm_update_dataset: str,
    svdllm_update_dataset_config: str,
    svdllm_update_split: str,
    svdllm_update_seq_len: int,
    svdllm_update_n_seqs: int,
    svdllm_update_batch_size: int,
    svdllm_update_max_tokens: int | None,
    svdllm_update_lr: float,
    svdllm_update_weight_decay: float,
    svdllm_update_adapter_rank: int,
) -> Dict:
    result = simple_evaluate(
        model="mamba_ssm_inprojx_outproj_compare",
        model_args={
            "pretrained": pretrained,
            "tokenizer": "EleutherAI/gpt-neox-20b",
            "dtype": "float16",
            "variant": variant,
            "rank": rank,
            "alpha": alpha,
            "cache_dir": str(output_dir / "eval_cache"),
            "calib_n_seqs": calib_n_seqs,
            "calib_batch_size": calib_batch_size,
            "svdllm_shrinkage": svdllm_shrinkage,
            "svd_search_param_ratio_target": svd_search_param_ratio_target,
            "svd_search_ppl_target": svd_search_ppl_target,
            "svd_search_ppl_delta_percent": svd_search_ppl_delta_percent,
            "svd_search_candidates": svd_search_candidates,
            "asvd_search_param_ratio_target": asvd_search_param_ratio_target,
            "asvd_search_ppl_target": asvd_search_ppl_target,
            "asvd_search_ppl_delta_percent": asvd_search_ppl_delta_percent,
            "asvd_search_candidates": asvd_search_candidates,
            "svdllm_search_param_ratio_target": svdllm_search_param_ratio_target,
            "svdllm_search_ppl_target": svdllm_search_ppl_target,
            "svdllm_search_ppl_delta_percent": svdllm_search_ppl_delta_percent,
            "svdllm_search_candidates": svdllm_search_candidates,
            "svdllm_update_dataset": svdllm_update_dataset,
            "svdllm_update_dataset_config": svdllm_update_dataset_config,
            "svdllm_update_split": svdllm_update_split,
            "svdllm_update_seq_len": svdllm_update_seq_len,
            "svdllm_update_n_seqs": svdllm_update_n_seqs,
            "svdllm_update_batch_size": svdllm_update_batch_size,
            "svdllm_update_max_tokens": svdllm_update_max_tokens,
            "svdllm_update_lr": svdllm_update_lr,
            "svdllm_update_weight_decay": svdllm_update_weight_decay,
            "svdllm_update_adapter_rank": svdllm_update_adapter_rank,
            "schedule_output_dir": str(output_dir),
        },
        tasks=tasks,
        num_fewshot=num_fewshot,
        batch_size=batch_size,
        device=device,
        limit=limit,
        log_samples=False,
        bootstrap_iters=bootstrap_iters,
        random_seed=0,
        numpy_random_seed=1234,
        torch_random_seed=1234,
        fewshot_random_seed=1234,
    )
    return result


def summarize_results(results_by_variant: Dict[str, Dict], variants: List[str]) -> List[List[str]]:
    baseline = results_by_variant["baseline"]["results"]
    header = ["task", "metric", "baseline"]
    for variant in variants:
        if variant != "baseline":
            header.append(variant)
    for variant in variants:
        if variant != "baseline":
            header.append(f"{variant}_delta")
    pairwise = [variant for variant in variants if variant not in {"baseline", "svd"}] if "svd" in variants else []
    for variant in pairwise:
        header.append(f"{variant}_minus_svd")

    rows: List[List[str]] = [header]

    for task in baseline:
        metric, base_value = choose_primary_metric(baseline[task])
        row = [task, metric, f"{base_value:.6f}"]
        values = {"baseline": base_value}
        for variant in variants:
            if variant == "baseline":
                continue
            value = float(results_by_variant[variant]["results"][task][metric])
            values[variant] = value
            row.append(f"{value:.6f}")
        for variant in variants:
            if variant == "baseline":
                continue
            row.append(f"{values[variant] - base_value:+.6f}")
        for variant in pairwise:
            row.append(f"{values[variant] - values['svd']:+.6f}")
        rows.append(row)
    return rows


def parse_args(default_model_key: str) -> argparse.Namespace:
    model_config = MODEL_CONFIGS[default_model_key]
    parser = argparse.ArgumentParser(description=f"Compare baseline vs SVD vs fixed-rank ASVD vs separately configured compression-targeted and PPL-targeted search variants on the {model_config['label']} in_proj.x and out_proj targets jointly using lm-eval.")
    parser.add_argument("--tasks", default=",".join(DEFAULT_TASKS), help="Comma-separated lm-eval tasks.")
    parser.add_argument("--model", choices=sorted(MODEL_CONFIGS), default=default_model_key, help="Model preset controlling pretrained checkpoint and default output directory.")
    parser.add_argument("--variants", default=",".join(DEFAULT_VARIANTS), help="Comma-separated variants to run. Options: baseline,svd,svd_search_param,svd_search_ppl,asvd,asvd_search_param,asvd_search_ppl,svdllm,svdllm_search_param,svdllm_search_ppl. The svdllm variants now keep factorized Wu/Wv weights and run the sequential update stage after factorization.")
    parser.add_argument("--rank", type=int, default=model_config["rank"], help="Same rank for every compressed target (both in_proj.x and out_proj).")
    parser.add_argument("--alpha", type=float, default=0.5, help="ASVD alpha exponent.")
    parser.add_argument("--svd-search-param-ratio-target", type=float, default=0.9, help="Global compressed-parameter ratio target for plain SVD per-layer search.")
    parser.add_argument("--svd-search-ppl-target", type=float, default=-1.0, help="Optional calibration PPL target for plain SVD per-layer search. If > 0, this is used instead of the parameter-ratio target.")
    parser.add_argument("--svd-search-ppl-delta-percent", type=float, default=-1.0, help="If > 0 and --svd-search-ppl-target <= 0, derive the SVD search target as baseline_calibration_ppl * (1 + percent/100).")
    parser.add_argument("--svd-search-candidates", default="0.4,0.5,0.6,0.7,0.8,0.9", help="Comma-separated candidate compressed parameter ratios for each layer during plain SVD search.")
    parser.add_argument("--asvd-search-param-ratio-target", type=float, default=0.9, help="Global compressed-parameter ratio target for ASVD-style per-layer search.")
    parser.add_argument("--asvd-search-ppl-target", type=float, default=-1.0, help="Optional calibration PPL target for ASVD-style per-layer search. If > 0, this is used instead of the parameter-ratio target.")
    parser.add_argument("--asvd-search-ppl-delta-percent", type=float, default=-1.0, help="If > 0 and --asvd-search-ppl-target <= 0, derive the ASVD search target as baseline_calibration_ppl * (1 + percent/100).")
    parser.add_argument("--asvd-search-candidates", default="0.4,0.5,0.6,0.7,0.8,0.9", help="Comma-separated candidate compressed parameter ratios for each layer during ASVD-style search.")
    parser.add_argument("--svdllm-search-param-ratio-target", type=float, default=0.9, help="Global compressed-parameter ratio target for SVD-LLM-style per-layer search.")
    parser.add_argument("--svdllm-search-ppl-target", type=float, default=-1.0, help="Optional calibration PPL target for SVD-LLM-style per-layer search.")
    parser.add_argument("--svdllm-search-ppl-delta-percent", type=float, default=-1.0, help="If > 0 and --svdllm-search-ppl-target <= 0, derive the SVD-LLM search target as baseline_calibration_ppl * (1 + percent/100).")
    parser.add_argument("--svdllm-search-candidates", default="0.4,0.5,0.6,0.7,0.8,0.9", help="Comma-separated candidate compressed parameter ratios for each layer during SVD-LLM-style search.")
    parser.add_argument("--svdllm-shrinkage", type=float, default=0.0, help="Optional covariance shrinkage for SVD-LLM whiteners.")
    parser.add_argument("--svdllm-update-dataset", default="wikitext", help="Dataset used for the post-factorization sequential SVD-LLM update stage.")
    parser.add_argument("--svdllm-update-dataset-config", default="wikitext-2-raw-v1")
    parser.add_argument("--svdllm-update-split", default="train")
    parser.add_argument("--svdllm-update-seq-len", type=int, default=2048)
    parser.add_argument("--svdllm-update-n-seqs", type=int, default=256, help="Number of sequences used for each SVD-LLM update phase. Set 0 to disable the update stage.")
    parser.add_argument("--svdllm-update-batch-size", type=int, default=2)
    parser.add_argument("--svdllm-update-max-tokens", type=int, default=400000)
    parser.add_argument("--svdllm-update-lr", type=float, default=1e-3)
    parser.add_argument("--svdllm-update-weight-decay", type=float, default=0.0)
    parser.add_argument("--svdllm-update-adapter-rank", type=int, default=16, help="LoRA rank used inside each sequential SVD-LLM update phase.")
    parser.add_argument("--batch-size", type=int, default=model_config["batch_size"], help="lm-eval batch size.")
    parser.add_argument("--limit", type=float, default=None, help="lm-eval per-task sample limit. Use <1.0 for a percentage.")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-dir", default=None, help="Directory for results. Defaults to a model-specific folder.")
    parser.add_argument("--num-fewshot", type=int, default=0)
    parser.add_argument("--bootstrap-iters", type=int, default=0, help="0 disables stderr bootstrap for faster iteration.")
    parser.add_argument("--calib-n-seqs", type=int, default=32, help="Number of wikitext sequences used to estimate ASVD activation scales.")
    parser.add_argument("--calib-batch-size", type=int, default=model_config["calib_batch_size"])
    return parser.parse_args()


def main(default_model_key: str = "2p7b") -> None:
    args = parse_args(default_model_key)
    model_config = MODEL_CONFIGS[args.model]
    tasks = [task.strip() for task in args.tasks.split(",") if task.strip()]
    variants = [variant.strip().lower() for variant in args.variants.split(",") if variant.strip()]
    if "baseline" not in variants:
        variants = ["baseline"] + [v for v in variants if v != "baseline"]
    allowed_variants = set(DEFAULT_VARIANTS)
    invalid = [v for v in variants if v not in allowed_variants]
    if invalid:
        raise ValueError(f"Unsupported variants: {invalid}. Allowed: {sorted(allowed_variants)}")
    output_dir = Path(args.output_dir or model_config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    results_by_variant: Dict[str, Dict] = {}

    for variant in variants:
        print(f"\n=== Running {variant.upper()} ===")
        result = run_variant(
            pretrained=model_config["pretrained"],
            variant=variant,
            tasks=tasks,
            rank=args.rank,
            alpha=args.alpha,
            batch_size=args.batch_size,
            limit=args.limit,
            device=args.device,
            output_dir=output_dir,
            num_fewshot=args.num_fewshot,
            bootstrap_iters=args.bootstrap_iters,
            calib_n_seqs=args.calib_n_seqs,
            calib_batch_size=args.calib_batch_size,
            svdllm_shrinkage=args.svdllm_shrinkage,
            svd_search_param_ratio_target=args.svd_search_param_ratio_target,
            svd_search_ppl_target=args.svd_search_ppl_target,
            svd_search_ppl_delta_percent=args.svd_search_ppl_delta_percent,
            svd_search_candidates=args.svd_search_candidates,
            asvd_search_param_ratio_target=args.asvd_search_param_ratio_target,
            asvd_search_ppl_target=args.asvd_search_ppl_target,
            asvd_search_ppl_delta_percent=args.asvd_search_ppl_delta_percent,
            asvd_search_candidates=args.asvd_search_candidates,
            svdllm_search_param_ratio_target=args.svdllm_search_param_ratio_target,
            svdllm_search_ppl_target=args.svdllm_search_ppl_target,
            svdllm_search_ppl_delta_percent=args.svdllm_search_ppl_delta_percent,
            svdllm_search_candidates=args.svdllm_search_candidates,
            svdllm_update_dataset=args.svdllm_update_dataset,
            svdllm_update_dataset_config=args.svdllm_update_dataset_config,
            svdllm_update_split=args.svdllm_update_split,
            svdllm_update_seq_len=args.svdllm_update_seq_len,
            svdllm_update_n_seqs=args.svdllm_update_n_seqs,
            svdllm_update_batch_size=args.svdllm_update_batch_size,
            svdllm_update_max_tokens=args.svdllm_update_max_tokens,
            svdllm_update_lr=args.svdllm_update_lr,
            svdllm_update_weight_decay=args.svdllm_update_weight_decay,
            svdllm_update_adapter_rank=args.svdllm_update_adapter_rank,
        )
        results_by_variant[variant] = result

        out_path = output_dir / f"{variant}_results.json"
        with out_path.open("w") as f:
            json.dump(result, f, indent=2, default=_json_default)
        print(f"Saved {variant} results to {out_path}")
        schedule_path = output_dir / f"{variant}_schedule.json"
        if schedule_path.exists():
            schedule = json.loads(schedule_path.read_text())
            print(
                f"Saved {variant} schedule with overall param ratio "
                f"{schedule['overall_param_ratio']:.6f}"
            )

    summary_rows = summarize_results(results_by_variant, variants)
    summary_csv = output_dir / "summary.csv"
    with summary_csv.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(summary_rows)

    print("\nSummary")
    for row in summary_rows:
        print(" | ".join(row))
    print(f"\nSaved summary to {summary_csv}")


if __name__ == "__main__":
    main()
