"""整图姿态评估使用的像素误差、匹配和汇总口径。"""

import numpy as np


MATCH_IOU = 0.5
PCK_THRESHOLD = 0.1


def xyxy(box, width, height):
    x, y, w, h = box
    corners = np.array([x - w / 2, y - h / 2, x + w / 2, y + h / 2])
    return np.clip(corners, 0, 1) * [width, height, width, height]


def bbox_iou(boxes, targets):
    overlap = np.minimum(boxes[:, 2:], targets[:, 2:]) - np.maximum(
        boxes[:, :2], targets[:, :2]
    )
    intersection = np.maximum(overlap, 0).prod(axis=1)
    area_boxes = np.maximum(boxes[:, 2:] - boxes[:, :2], 0).prod(axis=1)
    area_targets = np.maximum(targets[:, 2:] - targets[:, :2], 0).prod(axis=1)
    return intersection / np.maximum(area_boxes + area_targets - intersection, 1e-8)


def evaluate(samples, predictions):
    sizes = predictions["size"]
    labels = np.stack([sample.label.joints for sample in samples])
    gt = labels[:, :, :2] * sizes[:, None, :]
    valid = labels[:, :, 2] > 0
    reference = np.linalg.norm(gt[:, 0] - gt[:, 9], axis=1)
    reference[~(valid[:, 0] & valid[:, 9])] = 0
    target_boxes = np.stack(
        [xyxy(s.label.box, *size) for s, size in zip(samples, sizes, strict=True)]
    )
    iou = bbox_iou(predictions["box"], target_boxes)
    matched = iou >= MATCH_IOU
    error = np.linalg.norm(predictions["xy"] - gt, axis=2)
    correct = matched[:, None] & (error < PCK_THRESHOLD * reference[:, None])
    return {
        "iou": iou,
        "matched": matched,
        "valid": valid,
        "covered": np.stack([sample.covered for sample in samples]),
        "error_px": error,
        "correct": correct,
        "reference_px": reference,
    }


def point_metrics(details, point_mask, image_mask):
    matched = details["matched"] & image_mask
    reference = details["reference_px"][:, None]
    error = details["error_px"]
    positions = point_mask & matched[:, None]
    count = int(positions.sum())
    pck_mask = point_mask & image_mask[:, None] & (reference > 0)
    correct_count = int((details["correct"] & pck_mask).sum())
    normalized = error / np.where(reference > 0, reference, np.nan)
    normalized = normalized[positions & np.isfinite(normalized)]
    sums = np.where(positions, error, 0).sum(axis=1)
    counts = positions.sum(axis=1)
    has_points = counts > 0

    def quantiles(values):
        return (
            np.percentile(values, [50, 75, 90]).tolist() if len(values) else [None] * 3
        )

    px_q = quantiles(sums[has_points] / counts[has_points])
    normalized_images = has_points & (reference[:, 0] > 0)
    nme_q = quantiles(
        100
        * sums[normalized_images]
        / counts[normalized_images]
        / reference[normalized_images, 0]
    )
    return {
        "valid_points": int((point_mask & image_mask[:, None]).sum()),
        "pck_points": int(pck_mask.sum()),
        "matched_points": count,
        "matched_images_with_points": int(has_points.sum()),
        "correct_points": correct_count,
        "pck10_pct": 100 * correct_count / int(pck_mask.sum())
        if pck_mask.any()
        else None,
        "mpjpe_px": float(sums.sum() / count) if count else None,
        "nme_pct": float(100 * normalized.mean()) if normalized.size else None,
        **dict(
            zip(
                ("image_error_median_px", "image_error_p75_px", "image_error_p90_px"),
                px_q,
            )
        ),
        **dict(
            zip(
                ("image_nme_median_pct", "image_nme_p75_pct", "image_nme_p90_pct"),
                nme_q,
            )
        ),
    }


def summarize(details, image_mask, point_mask):
    matched = details["matched"]
    detected = np.isfinite(details["iou"])
    return {
        "images": int(image_mask.sum()),
        "no_detection": int((image_mask & ~detected).sum()),
        "low_iou": int((image_mask & detected & ~matched).sum()),
        "matched_images": int((image_mask & matched).sum()),
        "recall50_pct": float(100 * matched[image_mask].mean())
        if image_mask.any()
        else None,
        **point_metrics(details, point_mask, image_mask),
    }
