"""Vessel and lesion masks from the released MAPLES-DR toolkits.

Both toolkits are used with their documented defaults:
  * fundus-lesions-toolkit: U-Net, weights trained on all datasets combined,
    inference at 1024 px on the auto-cropped retinal field, probabilities
    mapped back to the original image; class = argmax.
    The toolkit's auto-crop step fails under OpenCV 5 (cv2.findNonZero changed
    its return shape), so that one step is reproduced here line for line and the
    toolkit is called with its own auto-crop switched off; the model, weights,
    normalisation and the mapping back to the original image are the toolkit's.
    Channel order: 0 background, 1 cotton-wool spots, 2 exudates, 3 haemorrhages, 4 microaneurysms.
  * fundus-vessels-toolkit: U-Net/ResNet-34 trained on FIVES, mask = P(vessel) > 0.5,
    run on the image resized to `mask_width` (the model expects roughly 1000-1500 px).
    The toolkit package itself does not build at the pinned commit (its unrelated
    graph-matching Cython code fails to compile), so its released checkpoint is
    loaded directly and its `segment_vessels` steps are reproduced here: same
    architecture, same weights file, same /255 scaling, same 0.5 threshold.

Masks are stored at `mask_width` as one uint8 PNG per image:
    value = lesion class (0-4) + 8 * vessel + 16 * usable field
They are derived features, not clinical ground truth.
"""
from __future__ import annotations

import warnings

import cv2
import numpy as np

from .registration import fov_mask, resize_to_width

LESION_CODE = {"CWS": 1, "EX": 2, "HEM": 3, "MA": 4}
VESSEL_BIT, FOV_BIT = 8, 16


VESSEL_WEIGHTS_URL = "https://huggingface.co/gabriel-lepetitaimon/FundusVessel/resolve/main/Segmentation/resnet34.pt?download=true"
_vessel_model = {}


def vessel_model(device: str = "cuda"):
    """U-Net/ResNet-34 with the toolkit's released FIVES weights (cached after the first call)."""
    if device not in _vessel_model:
        import segmentation_models_pytorch as smp
        import torch

        model = smp.Unet("resnet34", encoder_weights=None, classes=2, activation="sigmoid")
        state = torch.hub.load_state_dict_from_url(
            VESSEL_WEIGHTS_URL, map_location="cpu", file_name="fundus_vessels_resnet34.pth", check_hash=False, progress=False
        )
        model.load_state_dict(state)
        _vessel_model[device] = model.eval().to(device)
    return _vessel_model[device]


def segment_vessels(img: np.ndarray, device: str = "cuda") -> np.ndarray:
    """Boolean vessel mask at the input size. `img` is HxWx3 uint8 in the channel order of cv2.imread."""
    import torch

    model = vessel_model(device)
    x = torch.from_numpy(img.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
    h, w = x.shape[-2:]
    ph, pw = (-h) % 32, (-w) % 32                               # the U-Net needs multiples of 32
    x = torch.nn.functional.pad(x, (pw // 2, pw - pw // 2, ph // 2, ph - ph // 2))
    with torch.inference_mode():
        y = model(x)[0, 1]
    y = y[ph // 2: ph // 2 + h, pw // 2: pw // 2 + w] > 0.5
    return y.cpu().numpy()


def _autofit(rgb: np.ndarray, size: int):
    """fundus_data_toolkit.autofit_fundus_resolution, reproduced (see module docstring)."""
    h, w = rgb.shape[:2]
    max_img = rgb.max(axis=2)
    _, roi = cv2.threshold(max_img, 0.05 * float(max_img.max()), 1, cv2.THRESH_BINARY)
    pts = cv2.findNonZero(roi).reshape(-1, 2)
    x0, x1, y0, y1 = int(pts[:, 0].min()), int(pts[:, 0].max()), int(pts[:, 1].min()), int(pts[:, 1].max())
    crop = rgb[y0:y1, x0:x1]
    margins = (y0, h - y1, x0, w - x1)
    f = size / max(crop.shape[:2])
    img = cv2.resize(crop, dsize=None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
    hh, ww = img.shape[:2]
    padh = ((size - hh) // 2, (size - hh) // 2 + (size - hh) % 2)
    padw = ((size - ww) // 2, (size - ww) // 2 + (size - ww) % 2)
    params = {"pad": margins, "resize": 1.0 / f, "crop": (padh[0], padh[0] + hh, padw[0], padw[0] + ww)}
    return np.pad(img, (padh, padw, (0, 0))), params


def segment_lesions(rgb: np.ndarray, device: str = "cuda", size: int = 1024) -> np.ndarray:
    """Lesion class map (uint8, 0-4) at the size of `rgb`."""
    import torch
    from fundus_data_toolkit.functional import reverse_autofit_tensor
    from fundus_lesions_toolkit.models import segment

    fitted, params = _autofit(rgb, size)
    prob = segment(fitted, image_resolution=size, autofit_resolution=False, reverse_autofit=False, device=device)
    prob = reverse_autofit_tensor(prob, **params)
    cls = torch.argmax(prob, dim=0).to(torch.uint8)
    cls[~torch.any(prob > 0, dim=0)] = 0                      # padded border -> background, as the toolkit does
    cls = cls.cpu().numpy()
    if cls.shape != rgb.shape[:2]:                             # rounding in the inverse resize can be off by a pixel
        cls = cv2.resize(cls, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
    return cls


def segment_image(img_bgr: np.ndarray, mask_width: int, device: str = "cuda") -> np.ndarray:
    """Return the packed uint8 mask at `mask_width`."""
    rgb = np.ascontiguousarray(img_bgr[:, :, ::-1])
    small_bgr = resize_to_width(img_bgr, mask_width)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cls = segment_lesions(rgb, device=device)
        vessels = segment_vessels(small_bgr, device=device)
    h, w = small_bgr.shape[:2]
    cls_small = cv2.resize(cls, (w, h), interpolation=cv2.INTER_NEAREST)
    fov = fov_mask(small_bgr)
    packed = cls_small.astype(np.uint8)
    packed[~(fov > 0)] = 0                                     # nothing outside the usable field
    packed = packed + VESSEL_BIT * (np.asarray(vessels, dtype=bool) & (fov > 0)).astype(np.uint8)
    packed = packed + FOV_BIT * (fov > 0).astype(np.uint8)
    return packed


def unpack(packed: np.ndarray) -> dict:
    lesion = packed & 7
    out = {name: (lesion == code).astype(np.uint8) for name, code in LESION_CODE.items()}
    out["vessel"] = ((packed & VESSEL_BIT) > 0).astype(np.uint8)
    out["fov"] = ((packed & FOV_BIT) > 0).astype(np.uint8)
    return out


def write_mask(path, packed: np.ndarray) -> None:
    ok, buf = cv2.imencode(".png", packed)
    if not ok:
        raise IOError(f"cannot encode mask for {path}")
    buf.tofile(str(path))


def read_mask(path) -> np.ndarray:
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
