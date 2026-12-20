import numpy as np


def analyze(grid, anchor):
    centered = grid - grid.mean()
    power = np.abs(np.fft.fftn(centered, norm="ortho")) ** 2
    total = power.sum()
    size = grid.shape[0]
    frequency = np.fft.fftfreq(size) * size
    radius_squared = sum(axis ** 2 for axis in np.ix_(*([frequency] * grid.ndim)))
    low = radius_squared <= 1
    # Preserve conjugate symmetry with a radial mask.
    coefficients = np.fft.fftn(centered, norm="ortho")
    low_grid = np.fft.ifftn(coefficients * low, norm="ortho").real + grid.mean()
    # Compare orthonormal DCT-II using the same number of non-DC modes.
    n = np.arange(size)
    dct = np.cos(np.pi / size * n[:, None] * (n + 0.5)) * np.sqrt(2 / size)
    dct[0] /= np.sqrt(2)
    modes = dct @ centered if grid.ndim == 1 else dct @ centered @ dct.T
    radius = sum(axis ** 2 for axis in np.ix_(*([n] * grid.ndim)))
    keep = np.argsort(radius.ravel(), kind="stable")[: np.count_nonzero(low)]
    retained = np.zeros_like(modes)
    retained.flat[keep] = modes.flat[keep]
    dct_grid = dct.T @ retained if grid.ndim == 1 else dct.T @ retained @ dct
    positive = power[power > 0] / total if total else []
    result = {
        "minimum": float(grid.min()), "maximum": float(grid.max()),
        "minimum_index": list(map(int, np.unravel_index(grid.argmin(), grid.shape))),
        "anchor_index": anchor, "anchor_loss": float(grid[tuple(anchor)]),
        "std": float(grid.std()),
        "dft_low_non_dc_modes": int(np.count_nonzero(low) - 1),
        "dft_low_energy_fraction": float(power[low].sum() / total) if total else None,
        "dft_entropy": float(-np.sum(np.asarray(positive) * np.log(positive))) if total else None,
        "dft_low_rmse": float(np.sqrt(np.mean((grid - low_grid) ** 2))),
        "dct_low_rmse": float(np.sqrt(np.mean((centered - dct_grid) ** 2))),
        "dft_round_trip_max_error": float(
            np.max(np.abs(np.fft.ifftn(coefficients, norm="ortho").real - centered))
        ),
        "rms_loss_difference_by_axis": [],
    }
    for axis in range(grid.ndim):
        values = np.moveaxis(grid, axis, 0)
        result["rms_loss_difference_by_axis"].append([
            {"lag_codes": lag,
             "ordinary": float(np.sqrt(np.mean((values[lag:] - values[:-lag]) ** 2))),
             "periodic": float(np.sqrt(np.mean((values - np.roll(values, lag, axis=0)) ** 2)))}
            for lag in range(1, size // 2 + 1)
        ])
    if grid.ndim == 2:
        i, j = anchor
        interaction = grid - grid[:, j, None] - grid[None, i, :] + grid[i, j]
        result["interaction_rms"] = float(np.sqrt(np.mean(interaction ** 2)))
    return result
