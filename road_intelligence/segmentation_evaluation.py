"""Evaluate the saved CamVid segmenter and export detection-stage context.

The evaluation uses the model's checkpoint-defined class indices and the
sequence-held-out test frames. It writes metrics for valid mask pixels and a
per-frame class-area summary that the detector consumes as scene context.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import models

from .paths import resolve_camvid_root
from .runtime import select_device


TEST_SEQUENCE_ID = "0001TP"

RANDOM_SEED = 521


class ConvBlock(nn.Module):
    """Two-convolution block used by the saved CamVid baseline segmenter."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        return self.block(tensor)

class BaselineSegmentationCNN(nn.Module):
    """U-shaped encoder/decoder matching the saved baseline checkpoint.

    Skip connections retain high-resolution spatial details from each encoder
    stage; preserving these exact layer dimensions is necessary to load the
    existing checkpoint strictly.
    """

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.enc1, self.enc2, self.enc3 = (
            ConvBlock(3, 32),
            ConvBlock(32, 64),
            ConvBlock(64, 128),
        )
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = ConvBlock(128, 256)
        self.up3, self.dec3 = nn.ConvTranspose2d(256, 128, 2, stride=2), ConvBlock(
            256, 128
        )
        self.up2, self.dec2 = nn.ConvTranspose2d(128, 64, 2, stride=2), ConvBlock(
            128, 64
        )
        self.up1, self.dec1 = nn.ConvTranspose2d(64, 32, 2, stride=2), ConvBlock(
            64, 32
        )
        self.classifier = nn.Conv2d(32, num_classes, 1)

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        enc1 = self.enc1(tensor)
        enc2 = self.enc2(self.pool(enc1))
        enc3 = self.enc3(self.pool(enc2))
        bottleneck = self.bottleneck(self.pool(enc3))
        dec3 = self.dec3(torch.cat([self.up3(bottleneck), enc3], dim=1))
        dec2 = self.dec2(torch.cat([self.up2(dec3), enc2], dim=1))
        dec1 = self.dec1(torch.cat([self.up1(dec2), enc1], dim=1))
        return self.classifier(dec1)


class ImprovedConvBlock(nn.Module):
    """Convolution block matching the improved U-Net checkpoint architecture."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                in_channels=out_channels,
                out_channels=out_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        return self.block(tensor)


class ImprovedDecoderBlock(nn.Module):
    """Upsample decoder features, concatenate a matching encoder skip, and refine."""

    def __init__(
        self, in_channels: int, skip_channels: int, out_channels: int
    ) -> None:
        super().__init__()
        self.conv = ImprovedConvBlock(in_channels + skip_channels, out_channels)

    def forward(self, tensor: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        tensor = F.interpolate(
            tensor, size=skip.shape[2:], mode="bilinear", align_corners=False
        )
        return self.conv(torch.cat([tensor, skip], dim=1))


class ImprovedUNetResNet18(nn.Module):
    """U-Net decoder and ResNet-18 encoder matching Notebook 06's checkpoint."""

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        # The checkpoint contains trained encoder weights; avoid downloading
        # ImageNet weights when constructing the model for inference.
        self.encoder = models.resnet18(weights=None)
        self.stem_conv = self.encoder.conv1
        self.stem_bn = self.encoder.bn1
        self.stem_relu = self.encoder.relu
        self.maxpool = self.encoder.maxpool
        self.layer1 = self.encoder.layer1
        self.layer2 = self.encoder.layer2
        self.layer3 = self.encoder.layer3
        self.layer4 = self.encoder.layer4
        self.dec4 = ImprovedDecoderBlock(512, 256, 256)
        self.dec3 = ImprovedDecoderBlock(256, 128, 128)
        self.dec2 = ImprovedDecoderBlock(128, 64, 96)
        self.dec1 = ImprovedDecoderBlock(96, 64, 64)
        self.final_conv = ImprovedConvBlock(64, 32)
        self.classifier = nn.Conv2d(32, num_classes, kernel_size=1)

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        input_size = tensor.shape[2:]
        stem = self.stem_relu(self.stem_bn(self.stem_conv(tensor)))
        encoded = self.maxpool(stem)
        enc1 = self.layer1(encoded)
        enc2 = self.layer2(enc1)
        enc3 = self.layer3(enc2)
        enc4 = self.layer4(enc3)
        decoded = self.dec4(enc4, enc3)
        decoded = self.dec3(decoded, enc2)
        decoded = self.dec2(decoded, enc1)
        decoded = self.dec1(decoded, stem)
        decoded = F.interpolate(
            decoded, size=input_size, mode="bilinear", align_corners=False
        )
        return self.classifier(self.final_conv(decoded))


class CamVidSegmentationDataset(Dataset):
    """Load images and map source mask IDs to checkpoint class indices.

    Images are resized in RGB order and normalized with the checkpoint's
    ImageNet statistics. Masks use nearest-neighbor resizing so interpolation
    cannot invent categorical labels; unknown IDs are ignored in metrics.
    """

    def __init__(
        self,
        image_paths: list[Path],
        mask_dir: Path,
        source_id_to_model_id: dict[int, int],
        ignore_index: int,
        image_size: tuple[int, int],
        image_mean: tuple[float, float, float],
        image_std: tuple[float, float, float],
    ) -> None:
        self.image_paths = image_paths
        self.mask_dir = mask_dir
        self.source_id_to_model_id = source_id_to_model_id
        self.ignore_index = ignore_index
        self.image_size = image_size
        self.image_mean = np.asarray(image_mean, dtype=np.float32)
        self.image_std = np.asarray(image_std, dtype=np.float32)

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        image_path = self.image_paths[index]
        mask_path = self.mask_dir / f"{image_path.stem}.png"
        image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        raw_mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
        if image_bgr is None or raw_mask is None:
            raise FileNotFoundError(f"Failed to load image/mask pair for {image_path.stem}")
        # OpenCV returns BGR, while the saved model's training transform expects RGB.
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        if raw_mask.ndim == 3:
            raw_mask = raw_mask[:, :, 0]
        image_rgb = cv2.resize(
            image_rgb, self.image_size, interpolation=cv2.INTER_LINEAR
        )
        raw_mask = cv2.resize(
            raw_mask, self.image_size, interpolation=cv2.INTER_NEAREST
        )
        # Start with every pixel ignored, then fill only source IDs understood by
        # the checkpoint; this keeps unknown labels out of the confusion matrix.
        target = np.full(raw_mask.shape, self.ignore_index, dtype=np.uint8)
        for source_id, model_id in self.source_id_to_model_id.items():
            if model_id != self.ignore_index:
                target[raw_mask == source_id] = model_id
        # Match Notebook 06's ImageNet-pretrained encoder preprocessing exactly.
        image_rgb = image_rgb.astype(np.float32) / 255.0
        image_rgb = (image_rgb - self.image_mean) / self.image_std
        image_tensor = torch.from_numpy(image_rgb.transpose(2, 0, 1).copy())
        target_tensor = torch.from_numpy(target.astype(np.int64))
        return image_tensor, target_tensor, image_path.stem

def _segmentation_metrics(
    confusion: np.ndarray, class_names: list[str]
) -> dict[str, Any]:
    """Derive pixel accuracy and per-class IoU from a truth-by-prediction matrix.

    Classes with no ground-truth or predicted pixels have an empty union and
    remain undefined (``None`` in the serialized report), rather than being
    treated as perfect or zero-performing classes in the mean.
    """
    true_positive = np.diag(confusion).astype(np.float64)
    ground_truth_pixels = confusion.sum(axis=1).astype(np.float64)
    predicted_pixels = confusion.sum(axis=0).astype(np.float64)
    union = ground_truth_pixels + predicted_pixels - true_positive
    class_iou = np.divide(
        true_positive, union, out=np.full_like(union, np.nan), where=union > 0
    )
    class_accuracy = np.divide(
        true_positive,
        ground_truth_pixels,
        out=np.full_like(ground_truth_pixels, np.nan),
        where=ground_truth_pixels > 0,
    )
    total_pixels = float(confusion.sum())
    return {
        "pixel_accuracy": float(true_positive.sum() / total_pixels) if total_pixels else None,
        "mean_class_accuracy": (
            float(np.nanmean(class_accuracy))
            if np.isfinite(class_accuracy).any()
            else None
        ),
        "mean_iou": float(np.nanmean(class_iou)) if np.isfinite(class_iou).any() else None,
        "valid_pixels": int(total_pixels),
        "per_class": [
            {
                "class": name,
                "iou": float(class_iou[index]) if np.isfinite(class_iou[index]) else None,
                "pixel_accuracy": (
                    float(class_accuracy[index])
                    if np.isfinite(class_accuracy[index])
                    else None
                ),
                "ground_truth_pixels": int(ground_truth_pixels[index]),
                "predicted_pixels": int(predicted_pixels[index]),
            }
            for index, name in enumerate(class_names)
        ],
    }

def evaluate_camvid_segmentation(
    project_root: str | Path | None = None,
    *,
    batch_size: int = 4,
    sequence_id: str = TEST_SEQUENCE_ID,
) -> dict[str, Any]:
    """Evaluate the improved segmenter and write metrics plus per-frame context.

    The improved U-Net/ResNet-18 checkpoint is authoritative for class order,
    source-label mapping, image dimensions, normalization, and ignored-label
    index. The test sequence is intentionally fixed at 124 paired frames so a
    missing mask or split mismatch fails visibly.
    """
    root, camvid = resolve_camvid_root(project_root)
    image_dir = camvid / "images"
    mask_dir = camvid / "bluechannel"
    checkpoint_path = (
        camvid / "models" / "improved_unet_resnet18" / "best_unet_resnet18.pth"
    )
    output_dir = camvid / "outputs" / "object_intelligence"
    for required in (image_dir, mask_dir, checkpoint_path):
        if not required.exists():
            raise FileNotFoundError(f"Required segmentation asset is missing: {required}")
    output_dir.mkdir(parents=True, exist_ok=True)

    device = select_device()
    # Load tensors onto the selected device, while keeping the checkpoint's
    # training metadata available for exact preprocessing and label decoding.
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    class_names = checkpoint["class_names"]
    number_of_classes = int(checkpoint["num_classes"])
    ignore_index = int(checkpoint["ignore_index"])
    if len(class_names) != number_of_classes:
        raise ValueError("Segmentation checkpoint class mapping does not match num_classes")
    source_id_to_model_id = {
        int(source_id): int(model_id)
        for source_id, model_id in checkpoint["source_id_to_model_id"].items()
    }
    image_size = tuple(int(value) for value in checkpoint["image_size"])
    image_mean = tuple(float(value) for value in checkpoint["image_mean"])
    image_std = tuple(float(value) for value in checkpoint["image_std"])
    if (
        len(image_size) != 2
        or any(value <= 0 for value in image_size)
        or len(image_mean) != 3
        or len(image_std) != 3
        or any(value <= 0 for value in image_std)
    ):
        raise ValueError("Improved segmentation checkpoint has invalid preprocessing metadata")
    model = ImprovedUNetResNet18(number_of_classes).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    if "Road" not in class_names:
        raise ValueError("The segmentation checkpoint has no Road class")
    road_class_index = class_names.index("Road")

    image_paths = sorted(
        path
        for path in image_dir.iterdir()
        if path.suffix.lower() in {".png", ".jpg", ".jpeg"}
    )
    # Select the sequence-held-out split by filename prefix and require a paired
    # mask for every frame before beginning inference.
    test_image_paths = [
        path
        for path in image_paths
        if path.stem.rsplit("_", 1)[0] == sequence_id
        and (mask_dir / f"{path.stem}.png").is_file()
    ]
    if len(test_image_paths) != 124:
        raise ValueError(
            f"Expected 124 paired images for held-out sequence {sequence_id}, "
            f"found {len(test_image_paths)}."
        )
    dataset = CamVidSegmentationDataset(
        test_image_paths,
        mask_dir,
        source_id_to_model_id,
        ignore_index,
        image_size,
        image_mean,
        image_std,
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    confusion = np.zeros((number_of_classes, number_of_classes), dtype=np.int64)
    frame_context: dict[str, list[dict[str, Any]]] = {}
    qualitative_dir = output_dir / "segmentation_examples"
    qualitative_dir.mkdir(parents=True, exist_ok=True)
    palette = np.random.default_rng(RANDOM_SEED).integers(
        0, 256, size=(number_of_classes, 3), dtype=np.uint8
    )
    palette[road_class_index] = np.array([70, 130, 180], dtype=np.uint8)
    ignored_pixels = 0
    processed = 0

    with torch.inference_mode():
        for images, masks, stems in loader:
            predictions = model(images.to(device)).argmax(dim=1).cpu().numpy()
            targets = masks.numpy()
            for stem, target, prediction in zip(stems, targets, predictions):
                valid = (
                    (target != ignore_index)
                    & (target >= 0)
                    & (target < number_of_classes)
                )
                # Flatten each valid (truth, prediction) pair into one bincount
                # bucket: truth * class_count + prediction.
                encoded = (
                    target[valid].astype(np.int64) * number_of_classes
                    + prediction[valid].astype(np.int64)
                )
                confusion += np.bincount(
                    encoded, minlength=number_of_classes**2
                ).reshape(confusion.shape)
                ignored_pixels += int(np.count_nonzero(target == ignore_index))
                processed += 1
                counts = np.bincount(
                    prediction.ravel(), minlength=number_of_classes
                )
                # Export predicted area fractions for downstream context; this
                # is semantic scene context, not per-object detection ground truth.
                frame_context[stem] = [
                    {
                        "class": class_names[index],
                        "area_fraction": float(count / prediction.size),
                    }
                    for index, count in enumerate(counts)
                    if count > 0
                ]
                # Keep qualitative output bounded while evaluating every frame.
                if processed <= 4:
                    image_path = next(
                        path for path in test_image_paths if path.stem == stem
                    )
                    original = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
                    original = cv2.cvtColor(
                        cv2.resize(original, image_size), cv2.COLOR_BGR2RGB
                    )
                    overlay = cv2.addWeighted(
                        original, 0.55, palette[prediction], 0.45, 0
                    )
                    cv2.imwrite(
                        str(qualitative_dir / f"{stem}_overlay.png"),
                        cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR),
                    )
                    cv2.imwrite(
                        str(qualitative_dir / f"{stem}_prediction.png"),
                        prediction.astype(np.uint8),
                    )

    if processed != len(test_image_paths):
        raise RuntimeError(f"Evaluated {processed} of {len(test_image_paths)} test images")
    # Build all outputs from the same complete evaluation pass so reported
    # metrics and downstream per-frame context cover an identical split.
    report = _segmentation_metrics(confusion, class_names)
    report.update(
        {
            "ignored_pixels": ignored_pixels,
            "dataset": "CamVid",
            "split": "sequence-held-out test",
            "sequence_id": sequence_id,
            "model": "U-Net with pretrained ResNet-18 encoder",
            "checkpoint_epoch": int(checkpoint["epoch"]),
            "best_validation_mean_iou": float(checkpoint["best_val_miou"]),
            "ignore_index": ignore_index,
            "image_size": list(image_size),
            "metric_note": (
                "mIoU averages classes with non-empty union; ignored source IDs are excluded."
            ),
        }
    )
    report_path = output_dir / "camvid_segmentation_metrics.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with (output_dir / "camvid_segmentation_per_class.csv").open(
        "w", newline="", encoding="utf-8"
    ) as destination:
        writer = csv.DictWriter(destination, fieldnames=list(report["per_class"][0]))
        writer.writeheader()
        writer.writerows(report["per_class"])
    context_path = output_dir / "camvid_segmentation_context.json"
    context_path.write_text(
        json.dumps(
            {"sequence_id": sequence_id, "frames": frame_context},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    report["context_path"] = str(context_path)
    print(
        {
            key: report[key]
            for key in ("pixel_accuracy", "mean_class_accuracy", "mean_iou", "valid_pixels")
        }
    )
    print(f"Project: {root}; device: {device}; output: {output_dir}")
    return report
