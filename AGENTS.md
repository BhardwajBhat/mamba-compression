# AGENTS.md

## Scope

This file captures working context for the `compression/after` workspace so future agents do not need to rediscover the same script behavior and result interpretation.

## Repo Layout

- `mamba2_outproj_llm_eval_compare.py`
  Main evaluation driver for baseline, fixed-rank, and searched out-proj compression variants on Mamba2 models via `lm-eval`.
- `mamba2_inprojx_llm_eval_compare.py`
  Same evaluation workflow, but targeting only the `x` slice inside Mamba2 `in_proj`.
- `mamba2_inprojx_outproj_llm_eval_compare.py`
  Joint evaluation workflow over both `in_proj.x` and `out_proj`, with one global search budget across both target sets.
- `perlayer_search.py`
  Shared per-layer sensitivity calibration and layer-ratio search logic used by `*_search_param` and `*_search_ppl`.
- `mamba2_2p7b_outproj_llm_eval_compare/`
  Output directory from the 2.7B run discussed below.
- `mamba2_130m_outproj_llm_eval_compare/`
  Output directory for the 130M preset.
- `asvd_minimal.py`, `svdllm_minimal.py`
  Smaller standalone experimentation scripts.

## Primary Script Behavior

### `mamba2_outproj_llm_eval_compare.py`

- Compares variants:
  - `baseline`
  - `svd`
  - `svd_search_param`
  - `svd_search_ppl`
  - `asvd`
  - `asvd_search_param`
  - `asvd_search_ppl`
  - `svdllm`
  - `svdllm_search_param`
  - `svdllm_search_ppl`
- Current `svdllm` behavior:
  - Keeps `out_proj` compressed as factorized `Wu' @ Wv'` modules.
  - Runs the sequential update stage after factorization:
    - phase 1: update `Wu'` adapters while freezing `Wv'`
    - phase 2: update `Wv'` adapters while freezing `Wu'`
  - The update stage is controlled by `--svdllm-update-*` CLI flags.

### `mamba2_inprojx_llm_eval_compare.py`

- Targets the `x` sub-block inside `layer.mixer.in_proj`, not the whole packed `in_proj`.
- The slice boundaries are derived from Mamba2 forward semantics:
  - `d_mlp = (in_proj.out_features - 2*d_ssm - 2*ngroups*d_state - nheads) // 2`
  - `x_start = 2*d_mlp + d_ssm`
  - `x_end = x_start + d_ssm`
- For current Mamba2 checkpoints in this repo:
  - `d_mlp = 0`
  - `d_ssm = d_inner`
  - so `x` is the row range `[d_ssm : 2*d_ssm]`
- The script leaves the other packed outputs untouched:
  - prefix containing `z`
  - suffix containing `B`, `C`, and `dt`
- `svdllm` in this script factorizes only the `x` slice and wraps `in_proj` with a module that:
  - applies the original prefix rows unchanged
  - applies factorized `Wu' @ Wv'` only to the `x` rows
  - applies the original suffix rows unchanged
- Smoke-tested locally:
  - `variant='svd'` wrapper instantiated successfully on `state-spaces/mamba2-130m`
  - forward pass returned logits with shape `(1, 16, 50288)`

### `mamba2_inprojx_outproj_llm_eval_compare.py`

- Jointly targets:
  - `in_proj.x`
  - `out_proj`
- Search units are all `(layer, target_kind)` pairs:
  - one `inprojx` unit per layer
  - one `outproj` unit per layer
- Global search means:
  - one parameter-ratio target or one calibration-PPL target
  - the search is free to allocate compression across both target families
  - it can compress some `inprojx` units more and some `outproj` units less, or vice versa
- SVD-LLM in the combined script:
  - factorizes both target types
  - installs factorized wrappers for both targets in the same model
  - runs the same sequential update stage across all installed factorized modules
- Schedule output format differs from single-target scripts:
  - uses `per_target`
  - each row includes `unit_id`, `target`, `layer`, `shape`, `rank`, `param_ratio`
- Smoke-tested locally:
  - `variant='svd'` wrapper instantiated successfully on `state-spaces/mamba2-130m`
  - forward pass returned logits with shape `(1, 16, 50288)`
  - schedule overall param ratio reflected compression across both targets jointly

### Calibration Artifacts

- Token/block caches are written under each output dir's `eval_cache/`.
- Search sensitivity caches and selected ratio caches are also stored in `eval_cache/`.
- Schedules are written as:
  - `<variant>_schedule.json`
  - `<variant>_schedule.csv`
- Final lm-eval outputs are written as:
  - `<variant>_results.json`

## Search Semantics

### Critical Distinction: `*_search_param` vs `*_search_ppl`

- `*_search_param` enforces a compressed parameter ratio target.
- `*_search_ppl` enforces a calibration perplexity target.
- In `*_search_ppl` mode, the code does **not** also enforce the parameter ratio target.

Relevant code:

- In `mamba2_outproj_llm_eval_compare.py`, `*_search_ppl` passes:
  - `param_ratio_target = -1.0`
  - `ppl_target = <derived or explicit target>`
- See lines around the `apply_*_layer_search(...)` calls.

Consequence:

- The cache filename can still include `_pr0.900000_...`, but that does **not** mean `0.9` was enforced during `*_search_ppl`.
- In `*_search_ppl`, the search is free to compress harder than `0.9` if the calibration-set PPL check still passes.

### How the PPL Target Is Derived

- If `--*-search-ppl-target <= 0` and `--*-search-ppl-delta-percent > 0`, the script computes:
  - `target = baseline_calibration_ppl * (1 + delta_percent / 100)`
- This target is based on the internal calibration blocks, not on final `lm-eval` Wikitext perplexity.

Consequence:

- A run can satisfy the `10%` calibration PPL delta and still miss `10%` on final lm-eval perplexity.

### How Layer Search Works

Implemented in `perlayer_search.py`.

- `calibrate_layer_sensitivity(...)`
  - Reconstructs one layer at a time for each candidate ratio.
  - Measures calibration PPL with only that one layer changed.
- `search_layer_ratios(...)`
  - Builds a list of `(layer, ratio, one-layer PPL)` points.
  - Sorts them by descending one-layer PPL.
  - Binary-searches a threshold over that sorted list.
  - Combines all entries from `sorted_sensitivity[mid:]` into one candidate schedule.
  - Evaluates that combined schedule on the calibration blocks.

Important limitation:

- This is a greedy/approximate compositional search.
- It assumes one-layer damage rankings are informative for multi-layer combinations.
- That approximation is weaker for methods with stronger cross-layer interaction, including the whitening-based `svdllm` variant.

## 2.7B Run: Known Results

Directory:

- `mamba2_2p7b_outproj_llm_eval_compare/`

### Final Wikitext Results

From `summary.csv`:

- baseline: `11.464049`
- svd_search_ppl: `12.769557`
- asvd_search_ppl: `12.837891`
- svdllm_search_ppl: `13.891868`

Relative to baseline:

- `svd_search_ppl`: about `+11.39%`
- `asvd_search_ppl`: about `+11.98%`
- `svdllm_search_ppl`: about `+21.18%`

### Selected Overall Parameter Ratios

From the saved schedules:

- `svd_search_ppl`: `0.9171875`
- `asvd_search_ppl`: `0.859375`
- `svdllm_search_ppl`: `0.7921875`

Interpretation:

- `svdllm_search_ppl` compressed far more aggressively than `0.9`.
- That is expected under current code because `*_search_ppl` does not constrain param ratio.

### Saved Calibration PPL Target

The selected ratio-cache files for the 2.7B searched PPL runs were saved with:

- `ppl_target = 10.096487617492677`

This implies baseline calibration PPL was about:

- `9.178625`

This is lower than final Wikitext PPL, which is why “10% delta” on calibration does not equal “10% delta” on final eval.

## Practical Interpretation of `svdllm_search_ppl`

Why it came out much worse than expected:

1. The `10%` delta was against calibration PPL, not final lm-eval PPL.
2. The `0.9` parameter-ratio target was not enforced in `*_search_ppl`.
3. The search method is approximate and may generalize poorly from one-layer sensitivity to combined schedules.
4. The historical run in `mamba2_2p7b_outproj_llm_eval_compare/` predates the sequential update stage and should be interpreted as reconstruction-only SVD-LLM.

## Things To Check Before Trusting Search Results

- Open the saved `<variant>_schedule.json` and verify `overall_param_ratio`.
- Open the selected ratio cache under `eval_cache/` and confirm the `ppl_target`.
- Do not infer enforced constraints from the cache filename alone.
- Distinguish:
  - calibration perplexity
  - final lm-eval perplexity

## Current SVD-LLM Update Defaults

- Update dataset: `wikitext`
- Update config: `wikitext-2-raw-v1`
- Update split: `train`
- Update sequence length: `2048`
- Update sequences per phase: `256`
- Update batch size: `2`
- Update learning rate: `1e-3`
- Update adapter rank: `16`

These defaults are a practical local setup, not an exact reproduction of the paper's 50K Alpaca update corpus.

## 130M SVD-LLM FT Notes

These notes are specific to the post-factorization sequential update stage added to `svdllm`, `svdllm_search_param`, and `svdllm_search_ppl`.

### What the FT Stage Does

- Each compressed `out_proj` is kept as two factors:
  - `Wu'` with shape `[out_features, rank]`
  - `Wv'` with shape `[rank, in_features]`
- Recovery is done with LoRA-style low-rank adapters:
  - `Wu' <- Wu' + Bu @ Au`
  - `Wv' <- Wv' + Bv @ Av`
- Initialization:
  - `A` matrices are random (`kaiming_uniform_`)
  - `B` matrices are zero
  - so the effective update starts at exactly zero
- Sequential update order:
  - phase 1: optimize `Wu` adapters, freeze `Wv`
  - phase 2: optimize `Wv` adapters, freeze `Wu`
- Loss:
  - plain next-token cross-entropy on the update corpus
  - no teacher distillation yet
  - no early stopping / checkpoint rollback yet

### Meaning of Main FT Knobs

- `--svdllm-update-adapter-rank`
  - rank of the LoRA-style adapter update
  - larger means more trainable capacity and more instability risk
- `--svdllm-update-n-seqs`
  - number of token blocks used per update phase
  - total optimizer steps per phase = `n_seqs / batch_size`
- `--svdllm-update-lr`
  - optimizer learning rate for the adapter update stage

### 130M Search + FT Comparison

Baseline Wikitext PPL is about `25.855`.

Reference whitening-only searched run:

- directory: `mamba2_130m_outproj_llm_eval_compare/`
- `svdllm_search_ppl`: `31.360804`

Failed aggressive FT run:

- directory: `mamba2_130m_svdllm_search_ppl_with_ft_stronger/`
- settings:
  - `update_n_seqs = 512`
  - `update_batch_size = 4`
  - `update_lr = 1e-3`
  - `update_adapter_rank = 16`
- result:
  - `svdllm_search_ppl = 8869.433605`
- conclusion:
  - far too aggressive, destabilized the model

Stable but weak FT runs:

- `update_n_seqs = 128`
- `update_batch_size = 2`
- `update_lr = 1e-4`
- `update_adapter_rank = 8`
- result:
  - `31.799607`
- conclusion:
  - stable, but worse than whitening-only

Best result observed so far:

- `update_n_seqs = 256`
- `update_batch_size = 4`
- `update_lr = 5e-5`
- `update_adapter_rank = 4`
- result:
  - `31.342517`
- improvement vs whitening-only:
  - about `0.0183` PPL better
- conclusion:
  - stable and marginally better than whitening-only
  - improvement is real but very small

Slightly worse neighboring run:

- `update_n_seqs = 256`
- `update_batch_size = 4`
- `update_lr = 2e-5`
- `update_adapter_rank = 4`
- result:
  - `31.348920`

### Recommended “Good Enough” 130M FT Settings

Use these for the current codebase unless there is a reason to retune:

- `--svdllm-update-n-seqs 256`
- `--svdllm-update-batch-size 4`
- `--svdllm-update-lr 5e-5`
- `--svdllm-update-adapter-rank 4`

Interpretation:

- this is the best stable setting seen so far
- it helps slightly relative to whitening-only
- the gain is small enough that more blind hyperparameter sweeps are likely low-value

### Current Takeaway

- The sequential SVD-LLM update stage is now stable under conservative settings.
- In the current implementation, it provides only a marginal gain on 130M Wikitext.
- The likely next improvements are qualitative, not tiny LR sweeps:
  - teacher distillation from the baseline model
  - calibration-PPL checkpoint selection after whitening-only / after `Wu` / after `Wv`
  - gradient clipping
  - optional rollback to the best phase
  - larger / better update corpus

## Local Environment Notes

- `rg` was not available in this environment during prior inspection, so plain `grep`, `find`, `sed`, and `nl` were used.
- `uv run python ...` is approved and available for small local analysis scripts.
