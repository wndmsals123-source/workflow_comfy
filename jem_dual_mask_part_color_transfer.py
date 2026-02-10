import logging
from typing import Tuple

import torch
import torch.nn.functional as F


LOGGER = logging.getLogger(__name__)


def _to_bhwc_image(t: torch.Tensor) -> torch.Tensor:
    if t.ndim == 3:
        t = t.unsqueeze(0)
    if t.ndim != 4 or t.shape[-1] != 3:
        raise ValueError("IMAGE input must be [B,H,W,3] or [H,W,3].")
    return t.float()


def _to_bhw_mask(t: torch.Tensor) -> torch.Tensor:
    if t.ndim == 2:
        t = t.unsqueeze(0)
    elif t.ndim == 4 and t.shape[-1] == 1:
        t = t[..., 0]
    if t.ndim != 3:
        raise ValueError("MASK input must be [B,H,W], [H,W], or [B,H,W,1].")
    return t.float().clamp(0.0, 1.0)


def _gaussian_kernel1d(radius: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if radius <= 0:
        return torch.tensor([1.0], device=device, dtype=dtype)
    sigma = max(radius / 2.0, 1e-6)
    x = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    k = torch.exp(-(x * x) / (2.0 * sigma * sigma))
    k /= k.sum()
    return k


def _gaussian_blur(mask: torch.Tensor, radius: int) -> torch.Tensor:
    if radius <= 0:
        return mask
    b, h, w = mask.shape
    k1 = _gaussian_kernel1d(radius, mask.device, mask.dtype)
    kx = k1.view(1, 1, 1, -1)
    ky = k1.view(1, 1, -1, 1)
    x = mask.view(b, 1, h, w)
    x = F.pad(x, (radius, radius, 0, 0), mode="reflect")
    x = F.conv2d(x, kx)
    x = F.pad(x, (0, 0, radius, radius), mode="reflect")
    x = F.conv2d(x, ky)
    return x.view(b, h, w)


def _dilate(mask: torch.Tensor, pixels: int) -> torch.Tensor:
    if pixels <= 0:
        return mask
    k = 2 * pixels + 1
    x = mask.unsqueeze(1)
    x = F.max_pool2d(x, kernel_size=k, stride=1, padding=pixels)
    return x.squeeze(1)


def _center_pad_resize(img_bchw: torch.Tensor, out_h: int, out_w: int, is_mask: bool = False) -> torch.Tensor:
    b, c, h, w = img_bchw.shape
    if h == out_h and w == out_w:
        return img_bchw

    scale = min(out_w / w, out_h / h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    mode = "nearest" if is_mask else "bilinear"
    resized = F.interpolate(img_bchw, size=(new_h, new_w), mode=mode, align_corners=False if mode != "nearest" else None)

    pad_w = out_w - new_w
    pad_h = out_h - new_h
    left = pad_w // 2
    right = pad_w - left
    top = pad_h // 2
    bottom = pad_h - top

    return F.pad(resized, (left, right, top, bottom), mode="constant", value=0.0)


def _rgb_to_lab(rgb: torch.Tensor) -> torch.Tensor:
    # rgb in [0,1], shape [N,3]
    eps = 1e-6

    def srgb_to_linear(x: torch.Tensor) -> torch.Tensor:
        return torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)

    rgb_lin = srgb_to_linear(rgb)

    m = torch.tensor(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ],
        device=rgb.device,
        dtype=rgb.dtype,
    )

    xyz = rgb_lin @ m.T

    white = torch.tensor([0.95047, 1.0, 1.08883], device=rgb.device, dtype=rgb.dtype)
    xyz_n = xyz / white

    delta = 6 / 29

    def f(t: torch.Tensor) -> torch.Tensor:
        return torch.where(t > delta**3, t.pow(1 / 3), t / (3 * delta * delta) + 4 / 29)

    fx, fy, fz = f(xyz_n[:, 0] + eps), f(xyz_n[:, 1] + eps), f(xyz_n[:, 2] + eps)

    l = 116 * fy - 16
    a = 500 * (fx - fy)
    b = 200 * (fy - fz)
    return torch.stack([l, a, b], dim=1)


def _lab_to_rgb(lab: torch.Tensor) -> torch.Tensor:
    # lab shape [N,3]
    l, a, b = lab[:, 0], lab[:, 1], lab[:, 2]
    fy = (l + 16) / 116
    fx = fy + a / 500
    fz = fy - b / 200

    delta = 6 / 29

    def finv(t: torch.Tensor) -> torch.Tensor:
        return torch.where(t > delta, t**3, 3 * delta * delta * (t - 4 / 29))

    x = finv(fx)
    y = finv(fy)
    z = finv(fz)

    white = torch.tensor([0.95047, 1.0, 1.08883], device=lab.device, dtype=lab.dtype)
    xyz = torch.stack([x, y, z], dim=1) * white

    m_inv = torch.tensor(
        [
            [3.2404542, -1.5371385, -0.4985314],
            [-0.9692660, 1.8760108, 0.0415560],
            [0.0556434, -0.2040259, 1.0572252],
        ],
        device=lab.device,
        dtype=lab.dtype,
    )

    rgb_lin = xyz @ m_inv.T

    def linear_to_srgb(x: torch.Tensor) -> torch.Tensor:
        x = x.clamp(0.0, 1.0)
        return torch.where(x <= 0.0031308, 12.92 * x, 1.055 * (x ** (1 / 2.4)) - 0.055)

    return linear_to_srgb(rgb_lin).clamp(0.0, 1.0)


def _rgb_to_hsv(rgb: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    mx, mn = rgb.max(dim=1).values, rgb.min(dim=1).values
    diff = mx - mn

    h = torch.zeros_like(mx)
    mask = diff > 1e-8
    idx = (mx == r) & mask
    h[idx] = ((g[idx] - b[idx]) / diff[idx]) % 6
    idx = (mx == g) & mask
    h[idx] = ((b[idx] - r[idx]) / diff[idx]) + 2
    idx = (mx == b) & mask
    h[idx] = ((r[idx] - g[idx]) / diff[idx]) + 4
    h = h / 6.0

    s = torch.where(mx > 1e-8, diff / mx, torch.zeros_like(mx))
    v = mx
    return h, s, v


def _hsv_to_rgb(h: torch.Tensor, s: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    i = torch.floor(h * 6.0)
    f = h * 6.0 - i
    i = (i.long() % 6)

    p = v * (1 - s)
    q = v * (1 - f * s)
    t = v * (1 - (1 - f) * s)

    rgb = torch.zeros((h.shape[0], 3), device=h.device, dtype=h.dtype)
    for k, vals in enumerate([(v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q)]):
        mask = i == k
        if mask.any():
            rgb[mask, 0] = vals[0][mask]
            rgb[mask, 1] = vals[1][mask]
            rgb[mask, 2] = vals[2][mask]
    return rgb.clamp(0.0, 1.0)


class JEMDualMaskPartColorTransfer:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "source_image": ("IMAGE",),
                "ref_image": ("IMAGE",),
                "source_mask": ("MASK",),
                "ref_mask": ("MASK",),
                "resize_mode": (["center_pad"], {"default": "center_pad"}),
                "method": (["lab_mvgd"], {"default": "lab_mvgd"}),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "blur_radius": ("INT", {"default": 3, "min": 0, "max": 64, "step": 1}),
                "feather": ("INT", {"default": 8, "min": 0, "max": 128, "step": 1}),
                "keep_luminance": ("BOOLEAN", {"default": False}),
                "sat_clamp": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.01}),
                "min_mask_area": ("INT", {"default": 32, "min": 0, "max": 10_000_000, "step": 1}),
                "auto_dilate_px": ("INT", {"default": 0, "min": 0, "max": 64, "step": 1}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "run"
    CATEGORY = "JEM/Color"

    def run(
        self,
        source_image,
        ref_image,
        source_mask,
        ref_mask,
        resize_mode,
        method,
        strength,
        blur_radius,
        feather,
        keep_luminance,
        sat_clamp,
        min_mask_area,
        auto_dilate_px,
    ):
        source = _to_bhwc_image(source_image)
        ref = _to_bhwc_image(ref_image)
        sm = _to_bhw_mask(source_mask)
        rm = _to_bhw_mask(ref_mask)

        bs = source.shape[0]
        br = ref.shape[0]
        bsm = sm.shape[0]
        brm = rm.shape[0]
        b = max(bs, br, bsm, brm)

        def pick(x, i):
            return x[min(i, x.shape[0] - 1)]

        out = []
        for i in range(b):
            s = pick(source, i)
            r = pick(ref, i)
            m_s = pick(sm, i)
            m_r = pick(rm, i)

            h, w, _ = s.shape
            s_bchw = s.permute(2, 0, 1).unsqueeze(0)
            r_bchw = r.permute(2, 0, 1).unsqueeze(0)
            ms_bchw = m_s.unsqueeze(0).unsqueeze(0)
            mr_bchw = m_r.unsqueeze(0).unsqueeze(0)

            if resize_mode == "center_pad":
                r_bchw = _center_pad_resize(r_bchw, h, w, is_mask=False)
                ms_bchw = _center_pad_resize(ms_bchw, h, w, is_mask=True)
                mr_bchw = _center_pad_resize(mr_bchw, h, w, is_mask=True)

            s = s_bchw.squeeze(0).permute(1, 2, 0)
            r = r_bchw.squeeze(0).permute(1, 2, 0)
            m_s = ms_bchw.squeeze(0).squeeze(0).clamp(0.0, 1.0)
            m_r = mr_bchw.squeeze(0).squeeze(0).clamp(0.0, 1.0)

            m_s = _dilate(m_s.unsqueeze(0), auto_dilate_px).squeeze(0)
            m_r = _dilate(m_r.unsqueeze(0), auto_dilate_px).squeeze(0)

            if blur_radius > 0:
                m_s = _gaussian_blur(m_s.unsqueeze(0), blur_radius).squeeze(0).clamp(0.0, 1.0)
                m_r = _gaussian_blur(m_r.unsqueeze(0), blur_radius).squeeze(0).clamp(0.0, 1.0)

            src_area = (m_s > 1e-3).sum().item()
            ref_area = (m_r > 1e-3).sum().item()
            if src_area < min_mask_area or ref_area < min_mask_area:
                LOGGER.warning(
                    "JEMDualMaskPartColorTransfer pass-through: mask too small (source=%s, ref=%s, min=%s)",
                    src_area,
                    ref_area,
                    min_mask_area,
                )
                out.append(s)
                continue

            src_pixels = s.view(-1, 3)
            ref_pixels = r.view(-1, 3)
            src_w = m_s.reshape(-1)
            ref_w = m_r.reshape(-1)

            src_lab = _rgb_to_lab(src_pixels)
            ref_lab = _rgb_to_lab(ref_pixels)

            eps = 1e-6
            w_src_n = src_w / (src_w.sum() + eps)
            w_ref_n = ref_w / (ref_w.sum() + eps)

            mu_s = (src_lab * w_src_n[:, None]).sum(dim=0)
            mu_r = (ref_lab * w_ref_n[:, None]).sum(dim=0)
            std_s = torch.sqrt(((src_lab - mu_s) ** 2 * w_src_n[:, None]).sum(dim=0) + eps)
            std_r = torch.sqrt(((ref_lab - mu_r) ** 2 * w_ref_n[:, None]).sum(dim=0) + eps)

            transformed = (src_lab - mu_s) * (std_r / std_s) + mu_r

            if keep_luminance:
                transformed[:, 0] = src_lab[:, 0]

            rgb_t = _lab_to_rgb(transformed)

            if sat_clamp >= 0.0:
                h_t, s_t, v_t = _rgb_to_hsv(rgb_t)
                s_t = torch.clamp(s_t, 0.0, sat_clamp)
                rgb_t = _hsv_to_rgb(h_t, s_t, v_t)

            mixed = src_pixels * (1.0 - strength) + rgb_t * strength
            mixed = mixed.view_as(s)

            comp_mask = m_s
            if feather > 0:
                comp_mask = _gaussian_blur(comp_mask.unsqueeze(0), feather).squeeze(0).clamp(0.0, 1.0)

            comp_mask = comp_mask.unsqueeze(-1)
            composed = mixed * comp_mask + s * (1.0 - comp_mask)
            out.append(composed.clamp(0.0, 1.0))

        return (torch.stack(out, dim=0),)


NODE_CLASS_MAPPINGS = {
    "JEMDualMaskPartColorTransfer": JEMDualMaskPartColorTransfer,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "JEMDualMaskPartColorTransfer": "JEM Dual Mask Part Color Transfer",
}
