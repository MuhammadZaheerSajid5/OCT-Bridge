from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from .utils import denormalize_image

def save_gradcam_examples(
    model, dataset, device, out_dir, examples_per_class=2
):
    """
    Gradient-weighted activation map using the projected backbone feature map.
    Saves honest maps from the trained model; no synthetic heatmaps are created.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.eval()

    selected = {}
    for idx, sample in enumerate(dataset.samples):
        _, _, cls = sample
        if selected.get(cls, 0) >= examples_per_class:
            continue
        item = dataset[idx]
        image = item["image"].unsqueeze(0).to(device)
        label = item["label"].view(1).to(device)
        domain = item["domain"].view(1).to(device)

        model.zero_grad(set_to_none=True)
        out = model(image, domain, return_maps=True)
        fmap = out["projected_feature"]
        score = out["logits"][0, label.item()]
        score.backward()

        grad = fmap.grad
        if grad is None:
            continue
        weights = grad.mean(dim=(2,3), keepdim=True)
        cam = (weights * fmap).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(
            cam, size=image.shape[-2:], mode="bilinear", align_corners=False
        )[0,0]
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)

        gray = denormalize_image(image[0]).mean(0).detach().cpu().numpy()
        heat = cam.detach().cpu().numpy()

        fig, ax = plt.subplots(figsize=(6,6))
        ax.imshow(gray, cmap="gray")
        ax.imshow(heat, cmap="jet", alpha=0.35)
        ax.set_title(f"Evidence map: {cls}")
        ax.axis("off")
        fig.tight_layout()
        n = selected.get(cls, 0)
        fig.savefig(out_dir / f"{cls}_{n+1}_gradcam.png", dpi=300, bbox_inches="tight")
        fig.savefig(out_dir / f"{cls}_{n+1}_gradcam.pdf", bbox_inches="tight")
        plt.close(fig)
        selected[cls] = n + 1
