"""Minimal icon detector and Florence caption adapter."""
import os
from functools import lru_cache
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision.transforms import ToPILImage


_DEFAULT_MODEL_DIR = Path(__file__).resolve().parents[2] / "model"


@lru_cache(maxsize=2)
def get_caption_model_processor(model_name='florence2', model_name_or_path=None, device=None):
    from transformers import AutoProcessor, AutoModelForCausalLM
    if model_name != 'florence2':
        raise ValueError('This release uses Florence-2 for icon captions.')
    default_cap = _DEFAULT_MODEL_DIR / "OmniParser-v2.0" / "icon_caption"
    path = model_name_or_path or os.environ.get('FLORENCE_MODEL_PATH') or (str(default_cap) if default_cap.is_dir() else None)
    if not path:
        raise ValueError('Set FLORENCE_MODEL_PATH to the OmniParser Florence caption checkpoint.')
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    # OmniParser distributes caption weights separately from the Florence processor.
    default_proc = _DEFAULT_MODEL_DIR / "Florence-2-base"
    processor_path = os.environ.get('FLORENCE_PROCESSOR_PATH') or (str(default_proc) if default_proc.is_dir() else 'microsoft/Florence-2-base')
    processor = AutoProcessor.from_pretrained(processor_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        path, torch_dtype=torch.float16 if device == 'cuda' else torch.float32,
        trust_remote_code=True,
    ).to(device).eval()
    return {'model': model, 'processor': processor}


@lru_cache(maxsize=2)
def get_yolo_model(model_path=None):
    from ultralytics import YOLO
    default_yolo = _DEFAULT_MODEL_DIR / "OmniParser-v2.0" / "icon_detect" / "model.pt"
    path = model_path or os.environ.get('TRIFUSE_ICON_DETECTOR') or (str(default_yolo) if default_yolo.is_file() else None)
    if not path or not Path(path).is_file():
        raise FileNotFoundError('Set TRIFUSE_ICON_DETECTOR to the downloaded icon_detect/model.pt file.')
    return YOLO(path)


def _detect_boxes_yolo(image: Image.Image, yolo_model_path: str, min_area: int = 64):
    W, H = image.size
    yolo = get_yolo_model(yolo_model_path)
    result = yolo.predict(source=image, conf=0.03, iou=0.1, verbose=False)
    boxes = result[0].boxes.xyxy.cpu().numpy()
    confs = result[0].boxes.conf.cpu().numpy() if hasattr(result[0].boxes, 'conf') else [1.0] * len(boxes)
    def _area(b):
        x1, y1, x2, y2 = b
        return max(0, int(x2) - int(x1)) * max(0, int(y2) - int(y1))
    pairs = []
    for i, b in enumerate(boxes):
        if _area(b) > min_area:
            x1, y1, x2, y2 = [int(v) for v in b]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(W, x2), min(H, y2)
            if x2 > x1 and y2 > y1:
                pairs.append((float(confs[i] if i < len(confs) else 1.0), (x1, y1, x2, y2)))
    if len(pairs) > 96:
        pairs.sort(key=lambda x: x[0], reverse=True)
        pairs = pairs[:96]
    bbox_list = [p[1] for p in pairs]
    conf_list = [p[0] for p in pairs]
    return bbox_list, conf_list


def _crop_images_by_bboxes(img_array: np.ndarray, bbox_list: List[Tuple[int, int, int, int]], size: int = 64) -> List[Image.Image]:
    to_pil = ToPILImage()
    H, W = img_array.shape[:2]
    crops: List[Image.Image] = []
    for (x1, y1, x2, y2) in bbox_list:
        bw = max(1, x2 - x1)
        bh = max(1, y2 - y1)
        aspect = float(max(bw, bh)) / float(min(bw, bh))
        # Protect thin/tiny geometric icon crops (e.g. '-' minimize line or tiny glyph)
        # by expanding the shorter side toward a balanced button crop.
        if aspect > 1.75 or min(bw, bh) < 18:
            target_side = max(22, int(round(max(bw, bh) * 1.12)))
            cx = 0.5 * (x1 + x2)
            cy = 0.5 * (y1 + y2)
            half_w = max(0.5 * bw + 2.0, 0.5 * min(target_side, bw * 2.2))
            half_h = max(0.5 * bh + 2.0, 0.5 * min(target_side, bh * 2.2))
            cx1 = max(0, int(round(cx - half_w)))
            cy1 = max(0, int(round(cy - half_h)))
            cx2 = min(W, int(round(cx + half_w)))
            cy2 = min(H, int(round(cy + half_h)))
        else:
            pad_x = max(1, int(round(0.05 * bw)))
            pad_y = max(1, int(round(0.05 * bh)))
            cx1 = max(0, x1 - pad_x)
            cy1 = max(0, y1 - pad_y)
            cx2 = min(W, x2 + pad_x)
            cy2 = min(H, y2 + pad_y)
        crop = img_array[cy1:cy2, cx1:cx2]
        if crop.size == 0:
            crop = img_array[y1:y2, x1:x2]
        crop = cv2.resize(crop, (size, size))
        crops.append(to_pil(crop))
    return crops


def _batch_generate_captions(crops: List[Image.Image], model, processor, device: str, model_name: str) -> List[str]:
    captions: List[str] = []
    batch_size = 64
    is_florence = hasattr(model, 'config') and hasattr(model.config, 'name_or_path') and ('florence' in str(model.config.name_or_path).lower())
    prompt = "<CAPTION>" if is_florence or model_name == 'florence2' else "The image shows"
    for i in range(0, len(crops), batch_size):
        batch = crops[i:i + batch_size]
        if device == 'cuda':
            inputs = processor(images=batch, text=[prompt] * len(batch), return_tensors="pt", do_resize=False).to(
                device=device, dtype=torch.float16)
        else:
            inputs = processor(images=batch, text=[prompt] * len(batch), return_tensors="pt").to(device=device)
        with torch.no_grad():
            if is_florence or model_name == 'florence2':
                generated_ids = model.generate(
                    input_ids=inputs.get("input_ids"),
                    pixel_values=inputs.get("pixel_values"),
                    max_new_tokens=20,
                    num_beams=1,
                    do_sample=False,
                    use_cache=False
                )
            else:
                generated_ids = model.generate(
                    input_ids=inputs.get("input_ids"),
                    pixel_values=inputs.get("pixel_values"),
                    attention_mask=inputs.get("attention_mask", None),
                    max_new_tokens=50,
                    do_sample=False,
                    use_cache=False
                )
        generated_texts = processor.batch_decode(generated_ids, skip_special_tokens=True)
        captions.extend([t.strip() for t in generated_texts])
    return captions
