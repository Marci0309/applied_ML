"""Streamlit app: upload a plant leaf image, get top-3 predictions + Grad-CAM.

Run with:
    streamlit run src/deploy/app.py -- --checkpoint checkpoints/plant_disease_best.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

from src.data.transforms import IMAGENET_MEAN, IMAGENET_STD, build_eval_transform


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------


def _build_model_from_cfg(cfg: dict, num_classes: int) -> nn.Module:
    name = cfg["model"]["name"]
    if name == "cnn_scratch":
        from src.models.cnn_scratch import build_model

        return build_model(num_classes=num_classes)
    if name == "transfer":
        from src.models.transfer import build_model

        return build_model(num_classes=num_classes, pretrained=False, freeze_backbone=False)
    raise ValueError(f"Unsupported model: {name!r}")


@st.cache_resource
def load_model(checkpoint_path: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    classes = ckpt["classes"]
    cfg = ckpt["config"]
    model = _build_model_from_cfg(cfg, num_classes=len(classes)).to(device).eval()
    model.load_state_dict(ckpt["model_state"])
    return model, classes, cfg, device


# ---------------------------------------------------------------------------
# Grad-CAM
# ---------------------------------------------------------------------------


class GradCAM:
    """Minimal Grad-CAM implementation for a single conv target layer."""

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self._fwd = target_layer.register_forward_hook(self._save_activation)
        self._bwd = target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, _module, _inp, out: torch.Tensor) -> None:
        self.activations = out.detach()

    def _save_gradient(self, _module, _grad_in, grad_out) -> None:
        self.gradients = grad_out[0].detach()

    def close(self) -> None:
        self._fwd.remove()
        self._bwd.remove()

    def __call__(self, input_tensor: torch.Tensor, class_idx: int) -> np.ndarray:
        self.model.zero_grad()
        logits = self.model(input_tensor)
        score = logits[:, class_idx].sum()
        score.backward(retain_graph=False)

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # (B, C, 1, 1)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=input_tensor.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam.squeeze().cpu().numpy()
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max > cam_min:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)
        return cam


def _pick_target_layer(model: nn.Module) -> nn.Module:
    """Choose the last conv-feature stage for Grad-CAM."""
    if hasattr(model, "layer4"):
        return model.layer4  # ResNet-style
    if hasattr(model, "features"):
        return model.features  # ScratchCNN
    raise RuntimeError("Cannot locate a suitable Grad-CAM target layer.")


def _denormalize(t: torch.Tensor) -> np.ndarray:
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    img = (t.cpu() * std + mean).clamp(0, 1)
    return img.permute(1, 2, 0).numpy()


def overlay_heatmap(image_rgb: np.ndarray, cam: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    import matplotlib.cm as cm

    heatmap = cm.get_cmap("jet")(cam)[..., :3]  # drop alpha channel
    blended = (1 - alpha) * image_rgb + alpha * heatmap
    return np.clip(blended, 0, 1)


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------


def _resolve_checkpoint() -> Path:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/plant_disease_best.pt"))
    args, _ = parser.parse_known_args(sys.argv[1:])
    return args.checkpoint


def main() -> None:
    st.set_page_config(page_title="Plant Disease Classifier", page_icon="🌿", layout="wide")
    st.title("Plant Disease Classifier")
    st.caption("Upload a leaf image to get top-3 predictions and a Grad-CAM heatmap.")

    checkpoint_path = _resolve_checkpoint()
    if not checkpoint_path.exists():
        st.error(f"Checkpoint not found: {checkpoint_path}\n\nTrain first: `python -m src.training.train --config configs/default.yaml`")
        return

    model, classes, cfg, device = load_model(str(checkpoint_path))
    transform = build_eval_transform(cfg["data"]["image_size"])

    uploaded = st.file_uploader("Leaf image", type=["jpg", "jpeg", "png"])
    if uploaded is None:
        st.info("Waiting for an image...")
        return

    pil_image = Image.open(uploaded).convert("RGB")
    tensor = transform(pil_image).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor)
        probs = F.softmax(logits, dim=1)[0]
    top_p, top_i = probs.topk(3)

    target_layer = _pick_target_layer(model)
    cam_extractor = GradCAM(model, target_layer)
    try:
        cam = cam_extractor(tensor, int(top_i[0].item()))
    finally:
        cam_extractor.close()

    image_rgb = _denormalize(tensor[0])
    overlay = overlay_heatmap(image_rgb, cam)

    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("Input")
        st.image(pil_image, use_container_width=True)
    with col_right:
        st.subheader("Grad-CAM")
        st.image(overlay, use_container_width=True, clamp=True)

    st.subheader("Top-3 predictions")
    for rank, (p, i) in enumerate(zip(top_p.tolist(), top_i.tolist()), start=1):
        st.markdown(f"**{rank}. {classes[i]}** — {p:.1%}")
        st.progress(float(p))


if __name__ == "__main__":
    main()
