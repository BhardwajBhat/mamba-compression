import os
from typing import Callable, Dict, List

import torch
import torch.nn.functional as F
from tqdm import tqdm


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


def truncated_svd_reconstruct(weight: torch.Tensor, rank: int) -> torch.Tensor:
    u, s, vh = torch.linalg.svd(weight.float(), full_matrices=False)
    r = min(rank, s.numel())
    return (u[:, :r] * s[:r].unsqueeze(0)) @ vh[:r, :]


def asvd_reconstruct(weight: torch.Tensor, rank: int, act_scale: torch.Tensor, alpha: float) -> torch.Tensor:
    scale = act_scale.to(device=weight.device, dtype=torch.float32).clamp_min(1e-6).pow(alpha)
    scaled_weight = weight.float() * scale.view(1, -1)
    scaled_low_rank = truncated_svd_reconstruct(scaled_weight, rank)
    return scaled_low_rank / scale.view(1, -1)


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


def rank_from_param_ratio(shape: torch.Size, param_ratio: float) -> int:
    out_features, in_features = int(shape[0]), int(shape[1])
    rank = int(param_ratio * out_features * in_features / max(1, out_features + in_features))
    rmax = min(out_features, in_features)
    return max(1, min(rank, rmax))


def _snapshot_outproj_weights(model) -> Dict[int, torch.Tensor]:
    return {
        idx: layer.mixer.out_proj.weight.detach().to("cpu", dtype=torch.float16).clone()
        for idx, layer in enumerate(model.backbone.layers)
    }


@torch.no_grad()
def _restore_outproj_weights(model, weight_cache: Dict[int, torch.Tensor]) -> None:
    for idx, layer in enumerate(model.backbone.layers):
        layer.mixer.out_proj.weight.copy_(
            weight_cache[idx].to(device=layer.mixer.out_proj.weight.device, dtype=layer.mixer.out_proj.weight.dtype)
        )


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
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            y.reshape(-1),
            reduction="sum",
        )
        total_nll += float(loss.item())
        total_tok += int(y.numel())

    return float(torch.exp(torch.tensor(total_nll / max(1, total_tok))).item())


@torch.no_grad()
def _apply_reconstruct_to_layers(
    model,
    ratios_by_layer: Dict[int, float],
    reconstruct_fn: Callable[[int, torch.Tensor, int], torch.Tensor],
) -> None:
    for idx, layer in enumerate(model.backbone.layers):
        ratio = ratios_by_layer.get(idx, 1.0)
        if ratio >= 1.0:
            continue
        op = layer.mixer.out_proj
        rank = rank_from_param_ratio(op.weight.shape, ratio)
        approx = reconstruct_fn(idx, op.weight.detach(), rank)
        op.weight.copy_(approx.to(device=op.weight.device, dtype=op.weight.dtype))


def _combined_param_ratio(model, ratios_by_layer: Dict[int, float]) -> float:
    total = 0.0
    compressed = 0.0
    for idx, layer in enumerate(model.backbone.layers):
        params = float(layer.mixer.out_proj.weight.numel())
        total += params
        compressed += params * ratios_by_layer.get(idx, 1.0)
    return compressed / max(1.0, total)


@torch.no_grad()
def calibrate_layer_sensitivity(
    model,
    blocks_cpu: torch.Tensor,
    param_ratio_candidates: List[float],
    reconstruct_fn: Callable[[int, torch.Tensor, int], torch.Tensor],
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

    base_weights = _snapshot_outproj_weights(model)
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
            _restore_outproj_weights(model, base_weights)
            op = layer.mixer.out_proj
            rank = rank_from_param_ratio(op.weight.shape, ratio)
            approx = reconstruct_fn(idx, op.weight.detach(), rank)
            op.weight.copy_(approx.to(device=op.weight.device, dtype=op.weight.dtype))
            ppl = evaluate_calibration_perplexity(model, blocks_cpu, device=device, batch_size=batch_size)
            sensitivity[idx][float(ratio)] = float(ppl)
            pbar.update(1)

    pbar.close()
    _restore_outproj_weights(model, base_weights)
    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        merged_candidates = sorted(set(cached_candidates + normalized_candidates))
        torch.save(
            {
                "metadata": {
                    "version": 1,
                    "candidate_ratios": merged_candidates,
                },
                "sensitivity": sensitivity,
            },
            cache_path,
        )
    return sensitivity


@torch.no_grad()
def search_layer_ratios(
    model,
    blocks_cpu: torch.Tensor,
    sensitivity_dict: Dict[int, Dict[float, float]],
    reconstruct_fn: Callable[[int, torch.Tensor, int], torch.Tensor],
    device: str,
    batch_size: int,
    param_ratio_target: float = -1.0,
    ppl_target: float = -1.0,
) -> Dict[int, float]:
    if param_ratio_target <= 0 and ppl_target <= 0:
        raise ValueError("Need either param_ratio_target > 0 or ppl_target > 0")

    base_weights = _snapshot_outproj_weights(model)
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
            _restore_outproj_weights(model, base_weights)
            _apply_reconstruct_to_layers(model, candidate, reconstruct_fn)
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
            _restore_outproj_weights(model, base_weights)
            _apply_reconstruct_to_layers(model, final_candidate, reconstruct_fn)
            final_ppl = evaluate_calibration_perplexity(model, blocks_cpu, device=device, batch_size=batch_size)
            if final_ppl < ppl_target and final_overall_ratio < best_overall_ratio:
                best_ratios = final_candidate
        elif final_overall_ratio > param_ratio_target and final_overall_ratio < best_overall_ratio:
            best_ratios = final_candidate

    _restore_outproj_weights(model, base_weights)
    return best_ratios


@torch.no_grad()
def apply_layer_search(
    model,
    blocks_cpu: torch.Tensor,
    param_ratio_candidates: List[float],
    reconstruct_fn: Callable[[int, torch.Tensor, int], torch.Tensor],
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
        _apply_reconstruct_to_layers(model, cached_ratios, reconstruct_fn)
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
    _apply_reconstruct_to_layers(model, ratios, reconstruct_fn)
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
        progress_desc="SVD sensitivity",
        method_tag="svd",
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
        progress_desc="ASVD sensitivity",
        method_tag=f"asvd_alpha_{float(alpha):.8f}",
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
        progress_desc="SVD-LLM sensitivity",
        method_tag="svdllm",
        sensitivity_cache_path=sensitivity_cache_path,
        ratio_cache_path=ratio_cache_path,
        param_ratio_target=param_ratio_target,
        ppl_target=ppl_target,
    )
