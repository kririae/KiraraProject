"""Compare linear RGB images without exposure or color adjustments, and render them as PNGs."""

from pathlib import Path

import mitsuba as mi
import numpy as np

DEFAULT_RELMSE_EPSILON = 1e-4
ABS_DIFF_LOG_MIN = 1e-4
ABS_DIFF_LOG_MAX = 1.0
BIAS_MAX_ABS = 0.05
BIAS_KERNEL_SIZE = 7
_MAGENTA = (255, 0, 255)
_CYAN = (0, 255, 255)
_EXACT_MATCH = (0x0C, 0x0C, 0x10)

# Magma by Stéfan van der Walt and Nathaniel Smith, as matplotlib lists it, in 8-bit sRGB.
_MAGMA = np.frombuffer(bytes.fromhex(
    "00000401000501010601010802010902020b02020d03030f030312040414050416060518"
    "06051a07061c08071e0907200a08220b09240c09260d0a290e0b2b100b2d110c2f120d31"
    "130d34140e36150e38160f3b180f3d19103f1a10421c10441d11471e114920114b21114e"
    "22115024125325125527125829115a2a115c2c115f2d11612f1163311165331067341069"
    "36106b38106c390f6e3b0f703d0f713f0f72400f74420f75440f76451077471078491078"
    "4a10794c117a4e117b4f127b51127c52137c54137d56147d57157e59157e5a167e5c167f"
    "5d177f5f187f601880621980641a80651a80671b80681c816a1c816b1d816d1d816e1e81"
    "701f81721f817320817521817621817822817922827b23827c23827e2482802582812581"
    "8326818426818627818827818928818b29818c29818e2a81902a81912b81932b80942c80"
    "962c80982d80992d809b2e7f9c2e7f9e2f7fa02f7fa1307ea3307ea5317ea6317da8327d"
    "aa337dab337cad347cae347bb0357bb2357bb3367ab5367ab73779b83779ba3878bc3978"
    "bd3977bf3a77c03a76c23b75c43c75c53c74c73d73c83e73ca3e72cc3f71cd4071cf4070"
    "d0416fd2426fd3436ed5446dd6456cd8456cd9466bdb476adc4869de4968df4a68e04c67"
    "e24d66e34e65e44f64e55064e75263e85362e95462ea5661eb5760ec5860ed5a5fee5b5e"
    "ef5d5ef05f5ef1605df2625df2645cf3655cf4675cf4695cf56b5cf66c5cf66e5cf7705c"
    "f7725cf8745cf8765cf9785df9795df97b5dfa7d5efa7f5efa815ffb835ffb8560fb8761"
    "fc8961fc8a62fc8c63fc8e64fc9065fd9266fd9467fd9668fd9869fd9a6afd9b6bfe9d6c"
    "fe9f6dfea16efea36ffea571fea772fea973feaa74feac76feae77feb078feb27afeb47b"
    "feb67cfeb77efeb97ffebb81febd82febf84fec185fec287fec488fec68afec88cfeca8d"
    "fecc8ffecd90fecf92fed194fed395fed597fed799fed89afdda9cfddc9efddea0fde0a1"
    "fde2a3fde3a5fde5a7fde7a9fde9aafdebacfcecaefceeb0fcf0b2fcf2b4fcf4b6fcf6b8"
    "fcf7b9fcf9bbfcfbbdfcfdbf"
), dtype=np.uint8).reshape(256, 3)

# Moreland's Cool-Warm diverging map at 33 evenly spaced points, as matplotlib's `coolwarm`
# lists it, in sRGB.
_COOL_WARM = np.array([
    [0.2298057, 0.298717966, 0.753683153], [0.26623388, 0.353094838, 0.801466763],
    [0.30386891, 0.406535296, 0.84495867], [0.342804478, 0.458757618, 0.883725899],
    [0.38301334, 0.50941904, 0.917387822], [0.424369608, 0.558148092, 0.945619588],
    [0.46666708, 0.604562568, 0.968154911], [0.509635204, 0.648280772, 0.98478814],
    [0.552953156, 0.688929332, 0.995375608], [0.596262162, 0.726149107, 0.999836203],
    [0.639176211, 0.759599947, 0.998151185], [0.681291281, 0.788964712, 0.990363227],
    [0.722193294, 0.813952739, 0.976574709], [0.761464949, 0.834302879, 0.956945269],
    [0.798691636, 0.849786142, 0.931688648], [0.833466556, 0.860207984, 0.901068838],
    [0.865395197, 0.86541021, 0.865395561], [0.897787179, 0.848937047, 0.820880546],
    [0.924127593, 0.827384882, 0.774508472], [0.944468518, 0.800927443, 0.726736146],
    [0.958852946, 0.769767752, 0.678007945], [0.96732803, 0.734132809, 0.628751763],
    [0.969954137, 0.694266682, 0.579375448], [0.966811177, 0.650421156, 0.530263762],
    [0.958003065, 0.602842431, 0.481775914], [0.943660866, 0.551750968, 0.434243684],
    [0.923944917, 0.49730856, 0.387970225], [0.89904617, 0.439559467, 0.343229596],
    [0.869186849, 0.378313092, 0.300267182], [0.834620542, 0.312874446, 0.259301199],
    [0.795631745, 0.24128379, 0.220525627], [0.752534934, 0.157246067, 0.184115123],
    [0.705673158, 0.01555616, 0.150232812],
])


def _rgb_hex(rgb: np.ndarray) -> str:
    r, g, b = (int(v) for v in rgb)
    return f"#{r:02x}{g:02x}{b:02x}"


DIAGNOSTIC_SCALES = {
    "abs_colormap": "magma",
    "abs_scale": "log10",
    "abs_min": ABS_DIFF_LOG_MIN,
    "abs_max": ABS_DIFF_LOG_MAX,
    "abs_stops": [_rgb_hex(_MAGMA[i]) for i in np.rint(np.linspace(0, 255, 9)).astype(np.intp)],
    "bias_colormap": "moreland_coolwarm",
    "bias_kernel": BIAS_KERNEL_SIZE,
    "bias_min": -BIAS_MAX_ABS,
    "bias_max": BIAS_MAX_ABS,
    "bias_stops": [_rgb_hex(np.rint(_COOL_WARM[i] * 255.0)) for i in range(0, len(_COOL_WARM), 4)],
}


def read_image(path: Path) -> np.ndarray:
    bitmap = mi.Bitmap(str(path)).convert(
        mi.Bitmap.PixelFormat.RGB, mi.Struct.Type.Float32, srgb_gamma=False
    )
    return np.array(bitmap, dtype=np.float64)


def compare(image: np.ndarray, expected: np.ndarray) -> tuple[dict, np.ndarray]:
    if image.shape != expected.shape:
        raise ValueError(f"image shapes differ: {image.shape} vs {expected.shape}")
    if not np.isfinite(image).all() or not np.isfinite(expected).all():
        raise ValueError("image contains NaN or infinity")
    error = np.abs(image - expected)
    return {
        "mae": float(np.mean(error)),
        "rmse": float(np.sqrt(np.mean(error * error))),
        "max_error": float(np.max(error)),
        "mean": image.mean(axis=(0, 1)).tolist(),
    }, error


def write_image(path: Path, image: np.ndarray) -> None:
    mi.Bitmap(np.asarray(image, dtype=np.float32)).write(str(path))


def _check_rgb_image(image: np.ndarray, name: str = "image") -> np.ndarray:
    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"expected non-empty RGB {name} of shape (H, W, 3), got {arr.shape}")
    return arr


def measure_image(
    image: np.ndarray, expected: np.ndarray, relmse_epsilon: float = DEFAULT_RELMSE_EPSILON
) -> dict:
    """Returns the metrics of an RGB image against an expected one, which JSON encodes without NaN.

    The error metrics cover the channel entries that are finite in both images, and
    `finite_fraction` is their share of all entries. `mean` and `max_linear` cover the
    finite entries of `image`. A metric with no entry to cover is None.

    `image` and `expected` must have one non-empty shape, `(height, width, 3)`.
    """
    image = _check_rgb_image(image, "image")
    expected = _check_rgb_image(expected, "expected")
    if image.shape != expected.shape:
        raise ValueError(f"expected two RGB images of one shape: {image.shape} vs {expected.shape}")
    height, width, _ = image.shape
    image_finite = np.isfinite(image)
    finite = image_finite & np.isfinite(expected)
    metrics = {
        "mae": None, "rmse": None, "relmse": None, "trimmed_relmse": None,
        "relmse_epsilon": float(relmse_epsilon), "mean_bias": None, "max_error": None,
        "mean": None, "max_linear": None,
        "nan_count": int(np.isnan(image).sum()),
        "inf_count": int(np.isinf(image).sum()),
        "neg_count": int((image[image_finite] < 0.0).sum()),
        "finite_fraction": float(finite.mean()),
        "width": width,
        "height": height,
    }

    if image_finite.any():
        metrics["max_linear"] = float(image[image_finite].max())
    counts = image_finite.sum(axis=(0, 1))
    if counts.all():
        sums = np.where(image_finite, image, 0.0).sum(axis=(0, 1))
        metrics["mean"] = (sums / counts).tolist()

    if not finite.any():
        return metrics
    difference = image[finite] - expected[finite]
    error = np.abs(difference)
    with np.errstate(over="ignore"):
        squared = difference * difference
        relative = squared / (expected[finite] ** 2 + relmse_epsilon)
    rmse_val = float(np.sqrt(squared.mean()))
    relmse_val = float(relative.mean())
    finite_rel = relative[np.isfinite(relative)]
    trimmed_val = (
        float(finite_rel[finite_rel <= np.percentile(finite_rel, 99.99)].mean())
        if finite_rel.size > 0
        else None
    )
    metrics.update({
        "mae": float(error.mean()),
        "rmse": rmse_val if np.isfinite(rmse_val) else None,
        "relmse": relmse_val if np.isfinite(relmse_val) else None,
        "trimmed_relmse": trimmed_val if trimmed_val is not None and np.isfinite(trimmed_val) else None,
        "mean_bias": float(difference.mean()),
        "max_error": float(error.max()),
    })
    return metrics


def write_srgb_png(image: np.ndarray, path: Path) -> None:
    """Writes a linear RGB image as an 8-bit sRGB PNG, marking non-finite pixels in magenta."""
    arr = _check_rgb_image(image, "image")
    mi.Bitmap(_to_srgb8(arr), mi.Bitmap.PixelFormat.RGB).write(str(path))


def write_diff_pngs(
    candidate: np.ndarray, reference: np.ndarray, out_dir: Path, prefix: str = ""
) -> dict[str, str]:
    """Writes fixed-scale absolute and signed-bias difference PNGs for a pair of RGB images.

    Writes `<prefix>diff_abs.png` and `<prefix>diff_bias.png` in `out_dir` using the scales
    in `DIAGNOSTIC_SCALES`, and returns a mapping from `<prefix><stem>_png` to each file name.
    `out_dir` must exist, and `candidate` and `reference` must share one non-empty RGB shape.
    """
    cand = _check_rgb_image(candidate, "candidate")
    ref = _check_rgb_image(reference, "reference")
    if cand.shape != ref.shape:
        raise ValueError(f"expected two RGB images of one shape: {cand.shape} vs {ref.shape}")
    images = {
        "diff_abs": _to_abs_diff8(cand, ref),
        "diff_bias": _to_bias8(cand, ref),
    }
    files = {}
    for stem, pixels in images.items():
        name = f"{prefix}{stem}.png"
        mi.Bitmap(pixels, mi.Bitmap.PixelFormat.RGB).write(str(out_dir / name))
        files[f"{prefix}{stem}_png"] = name
    return files


def _to_srgb8(image: np.ndarray) -> np.ndarray:
    """Encodes linear RGB as 8-bit sRGB, clipped to [0, 1], with non-finite pixels in magenta."""
    linear = np.clip(np.where(np.isfinite(image), image, 0.0), 0.0, 1.0)
    encoded = np.where(
        linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1.0 / 2.4) - 0.055
    )
    pixels = np.rint(np.clip(encoded, 0.0, 1.0) * 255.0).astype(np.uint8)
    pixels[~np.isfinite(image).all(axis=2)] = _MAGENTA
    return pixels


def _to_abs_diff8(candidate: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Maps the mean absolute difference over RGB to Magma, with non-finite pixels in cyan."""
    valid = np.isfinite(candidate).all(axis=2) & np.isfinite(reference).all(axis=2)
    with np.errstate(invalid="ignore"):
        error = np.abs(candidate - reference).mean(axis=2)
    error = np.where(valid, error, 0.0)

    low, high = np.log10(ABS_DIFF_LOG_MIN), np.log10(ABS_DIFF_LOG_MAX)
    t = (np.log10(np.maximum(error, ABS_DIFF_LOG_MIN)) - low) / (high - low)
    pixels = _MAGMA[np.rint(np.clip(t, 0.0, 1.0) * 255.0).astype(np.intp)]
    pixels[error == 0.0] = _EXACT_MATCH
    pixels[~valid] = _CYAN
    return pixels


def _to_bias8(candidate: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Maps the box-averaged mean signed difference over RGB to Cool-Warm.

    The average covers the finite pixels in a square of `BIAS_KERNEL_SIZE` pixels, with
    the edge pixels repeated beyond the border. Non-finite pixels are magenta.
    """
    valid = np.isfinite(candidate).all(axis=2) & np.isfinite(reference).all(axis=2)
    with np.errstate(invalid="ignore"):
        bias = (candidate - reference).mean(axis=2)
    weight = _box_sum(valid.astype(np.float64))
    bias = np.divide(
        _box_sum(np.where(valid, bias, 0.0)), weight, out=np.zeros_like(weight), where=weight > 0.0
    )

    t = np.clip((bias + BIAS_MAX_ABS) / (2.0 * BIAS_MAX_ABS), 0.0, 1.0)
    points = np.linspace(0.0, 1.0, len(_COOL_WARM))
    colors = np.stack([np.interp(t, points, _COOL_WARM[:, c]) for c in range(3)], axis=-1)
    pixels = np.rint(colors * 255.0).astype(np.uint8)
    pixels[~valid] = _MAGENTA
    return pixels


def _box_sum(values: np.ndarray) -> np.ndarray:
    """Sums a 2D array over a square of `BIAS_KERNEL_SIZE` pixels, repeating its edge pixels."""
    radius = BIAS_KERNEL_SIZE // 2
    height, width = values.shape
    padded = np.pad(values, radius, mode="edge")
    vert = np.zeros((height, width + 2 * radius), dtype=np.float64)
    for k in range(BIAS_KERNEL_SIZE):
        vert += padded[k : k + height, :]
    out = np.zeros((height, width), dtype=np.float64)
    for k in range(BIAS_KERNEL_SIZE):
        out += vert[:, k : k + width]
    return out
