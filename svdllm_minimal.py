import numpy as np


def truncated_svd(matrix: np.ndarray, rank: int) -> np.ndarray:
    u, s, vh = np.linalg.svd(matrix, full_matrices=False)
    return (u[:, :rank] * s[:rank]) @ vh[:rank, :]


def svdllm_approx(weight: np.ndarray, cov: np.ndarray, rank: int, eps: float = 1e-6) -> np.ndarray:
    """
    Minimal SVD-LLM-style approximation.

    If S S^T ~= E[x x^T], SVD-LLM computes a rank-r approximation of W @ S
    and then maps back with S^{-1}, giving:

      W_hat = (W S)_r S^{-1}

    This is the whitening/truncation-aware part of SVD-LLM.
    """
    cov = 0.5 * (cov + cov.T)
    chol = np.linalg.cholesky(cov + eps * np.eye(cov.shape[0]))

    weighted = weight @ chol
    weighted_low_rank = truncated_svd(weighted, rank)
    return weighted_low_rank @ np.linalg.inv(chol)


def output_mse(weight: np.ndarray, approx: np.ndarray, inputs: np.ndarray) -> float:
    ref = inputs @ weight.T
    pred = inputs @ approx.T
    return float(np.mean((ref - pred) ** 2))


def main() -> None:
    rng = np.random.default_rng(0)

    n_in = 12
    n_out = 10
    n_samples = 4096
    rank = 3

    # Build correlated, anisotropic activations so a full covariance whitener matters.
    latent = rng.normal(size=(n_samples, n_in))
    mixing = np.eye(n_in)
    mixing[1, 0] = 0.9
    mixing[2, 0] = -0.7
    mixing[5, 4] = 0.8
    mixing[6, 4] = 0.6
    scales = np.array([8.0, 1.5, 1.2, 1.0, 4.0, 1.0, 1.0, 0.8, 0.8, 0.7, 0.7, 0.7])
    inputs = latent @ mixing.T
    inputs = inputs * scales

    weight = rng.normal(scale=0.25, size=(n_out, n_in))
    weight[:, 0] += rng.normal(scale=2.5, size=n_out)
    weight[:, 1] += rng.normal(scale=1.0, size=n_out)
    weight[:, 4] += rng.normal(scale=1.8, size=n_out)

    cov = np.cov(inputs, rowvar=False)

    vanilla = truncated_svd(weight, rank)
    svdllm = svdllm_approx(weight, cov=cov, rank=rank)

    print(f"rank={rank}")
    print("top-left covariance block:")
    print(np.round(cov[:4, :4], 3))
    print()
    print("Weight reconstruction error")
    print(f"  vanilla SVD   : {np.linalg.norm(weight - vanilla):.6f}")
    print(f"  SVD-LLM-style : {np.linalg.norm(weight - svdllm):.6f}")
    print()
    print("Output error on calibration-like activations")
    print(f"  vanilla SVD   : {output_mse(weight, vanilla, inputs):.6f}")
    print(f"  SVD-LLM-style : {output_mse(weight, svdllm, inputs):.6f}")
    print()
    print("SVD-LLM usually optimizes activation-weighted reconstruction better,")
    print("even if plain weight-space error is not the minimum.")


if __name__ == "__main__":
    main()
