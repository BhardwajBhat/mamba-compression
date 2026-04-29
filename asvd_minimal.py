import numpy as np


def truncated_svd(matrix: np.ndarray, rank: int) -> np.ndarray:
    u, s, vh = np.linalg.svd(matrix, full_matrices=False)
    return (u[:, :rank] * s[:rank]) @ vh[:rank, :]


def asvd_approx(weight: np.ndarray, act_scale: np.ndarray, rank: int, alpha: float = 0.5) -> np.ndarray:
    """
    Minimal ASVD-style approximation.

    The paper uses a diagonal scaling matrix S built from activation statistics
    and decomposes W @ S instead of W directly, then applies S^{-1} at inference.
    """
    diag = np.clip(act_scale, 1e-8, None) ** alpha
    s = np.diag(diag)
    s_inv = np.diag(1.0 / diag)

    scaled_weight = weight @ s
    scaled_low_rank = truncated_svd(scaled_weight, rank)
    return scaled_low_rank @ s_inv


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
    alpha = 0.5

    # Most channels are ordinary, but channel 0 is a strong activation outlier.
    inputs = rng.normal(size=(n_samples, n_in))
    inputs[:, 0] *= 20.0
    inputs[:, 4] *= 4.0

    # Make the weight matrix depend heavily on those important channels.
    weight = rng.normal(scale=0.25, size=(n_out, n_in))
    weight[:, 0] += rng.normal(scale=3.0, size=n_out)
    weight[:, 4] += rng.normal(scale=1.5, size=n_out)

    act_scale = np.mean(np.abs(inputs), axis=0)

    vanilla = truncated_svd(weight, rank)
    act_aware = asvd_approx(weight, act_scale=act_scale, rank=rank, alpha=alpha)

    print(f"rank={rank}, alpha={alpha}")
    print("activation scales:", np.round(act_scale, 3))
    print()
    print("Weight reconstruction error")
    print(f"  vanilla SVD : {np.linalg.norm(weight - vanilla):.6f}")
    print(f"  ASVD-style  : {np.linalg.norm(weight - act_aware):.6f}")
    print()
    print("Output error on calibration-like activations")
    print(f"  vanilla SVD : {output_mse(weight, vanilla, inputs):.6f}")
    print(f"  ASVD-style  : {output_mse(weight, act_aware, inputs):.6f}")
    print()
    print("First channel is the outlier; ASVD usually sacrifices a bit of plain")
    print("weight-space optimality to reduce error where the activations matter most.")


if __name__ == "__main__":
    main()
