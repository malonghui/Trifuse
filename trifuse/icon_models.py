"""Minimal icon detector, Florence caption adapter, and semantic icon re-ranker."""
import hashlib
import math
import os
import pickle
import re
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import label as _connected_components_2d
from torchvision.transforms import ToPILImage


_DEFAULT_MODEL_DIR = Path(__file__).resolve().parents[2] / "model"

_NOISY_GEOMETRIC_WORDS = {
    "line", "lines", "square", "rectangle", "circle", "oval", "icon",
    "button", "symbol", "shape", "image", "picture", "logo", "black",
    "white", "gray", "grey", "bar", "box", "arrow", "triangle", "dot",
}

_CONTROL_ACTION_VERBS = (
    "turn on", "turn off", "enable", "disable", "choose", "select", "set",
    "enter", "input", "type", "sort", "delete", "remove", "open", "get",
    "download", "adjust", "switch", "change", "allow", "check", "show",
    "don't show", "do not show",
)


def clean_and_filter_caption(caption: str) -> Tuple[str, float]:
    """Clean camelCase/duplicate tokens from Florence-2 captions and downweight generic geometry noise."""
    raw = str(caption or "").strip()
    if not raw:
        return "", 0.4
    spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", raw)
    words = re.findall(r"[A-Za-z0-9_+-]+", spaced)
    dedup: List[str] = []
    for w in words:
        if not dedup or dedup[-1].lower() != w.lower():
            dedup.append(w)
    cleaned = " ".join(dedup).strip()
    low_words = [w.lower() for w in dedup if len(w) >= 2]
    if not low_words:
        return cleaned, 0.45
    if all(w in _NOISY_GEOMETRIC_WORDS for w in low_words):
        return cleaned, 0.58
    return cleaned, 1.0


def bind_contextual_ocr_to_icons(
    question: str,
    icon_items: List[Dict],
    ocr_items: Optional[Sequence[Dict]],
    width: int,
    height: int,
) -> None:
    """Bind high-similarity OCR text labels to adjacent interactive icon/control boxes on the same row."""
    if not icon_items or not ocr_items:
        return
    q_low = str(question or "").lower().strip()
    if not any(v in q_low for v in _CONTROL_ACTION_VERBS):
        return
    strong_ocr = [
        it for it in ocr_items
        if float(it.get("similarity_score", 0.0)) >= 0.72 and it.get("bbox") and len(it["bbox"]) == 4
    ]
    if not strong_ocr:
        return
    strong_ocr.sort(key=lambda x: float(x.get("similarity_score", 0.0)), reverse=True)
    for o_it in strong_ocr[:2]:
        ox1, oy1, ox2, oy2 = [float(v) for v in o_it["bbox"]]
        ocx, ocy = 0.5 * (ox1 + ox2), 0.5 * (oy1 + oy2)
        oh = max(8.0, oy2 - oy1)
        o_sim = float(o_it.get("similarity_score", 0.0))
        best_icon = None
        best_dist = 1e9
        for c_it in icon_items:
            cb = c_it.get("bbox")
            if not cb or len(cb) != 4:
                continue
            cx1, cy1, cx2, cy2 = [float(v) for v in cb]
            ccx, ccy = 0.5 * (cx1 + cx2), 0.5 * (cy1 + cy2)
            # Skip if the icon box is just the OCR text box itself
            if abs(ccx - ocx) < 0.35 * (ox2 - ox1) and abs(ccy - ocy) < 0.35 * oh:
                continue
            dy = abs(ccy - ocy)
            if dy <= max(24.0, 0.90 * oh):
                dx = max(0.0, cx1 - ox2) if ccx >= ocx else max(0.0, ox1 - cx2)
                if dx <= 0.30 * float(width) and dx < best_dist:
                    best_dist = dx
                    best_icon = c_it
        if best_icon is not None:
            boosted_sim = max(float(best_icon.get("similarity_score", 0.0)), min(0.92, 0.88 * o_sim))
            best_icon["similarity_score"] = boosted_sim
            conf = float(best_icon.get("confidence", 0.5))
            best_icon["relevance_score"] = boosted_sim * (0.75 + 0.25 * min(1.0, conf / 0.50))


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


def _enable_reranker_vision_sdpa(model):
    import types
    try:
        from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import apply_rotary_pos_emb_vision
    except Exception:
        return
    visual = getattr(model, "visual", None) or getattr(getattr(model, "model", None), "visual", None)
    blocks = getattr(visual, "blocks", None)
    if not blocks:
        return

    def _sdpa_vision_attn_forward(attn_self, hidden_states, cu_seqlens, rotary_pos_emb=None, position_embeddings=None):
        seq_length = hidden_states.shape[0]
        q, k, v = attn_self.qkv(hidden_states).reshape(seq_length, 3, attn_self.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
        if position_embeddings is None:
            emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
            cos, sin = emb.cos(), emb.sin()
        else:
            cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb_vision(q, k, cos, sin)
        q = q.transpose(0, 1).unsqueeze(0)
        k = k.transpose(0, 1).unsqueeze(0)
        v = v.transpose(0, 1).unsqueeze(0)
        outs = []
        for i in range(1, len(cu_seqlens)):
            s0, s1 = int(cu_seqlens[i - 1]), int(cu_seqlens[i])
            if s1 > s0:
                outs.append(F.scaled_dot_product_attention(q[:, :, s0:s1, :], k[:, :, s0:s1, :], v[:, :, s0:s1, :], attn_mask=None, dropout_p=0.0))
        attn_output = torch.cat(outs, dim=2).squeeze(0).transpose(0, 1).reshape(seq_length, -1)
        return attn_self.proj(attn_output)

    for blk in blocks:
        attn_mod = getattr(blk, "attn", None)
        if attn_mod is not None and hasattr(attn_mod, "qkv"):
            attn_mod.forward = types.MethodType(_sdpa_vision_attn_forward, attn_mod)


_RERANKER_ALIASES = {
    "3b": "Qwen2.5-VL-3B-Instruct",
    "qwen2.5-vl-3b": "Qwen2.5-VL-3B-Instruct",
    "qwen2.5-vl-3b-instruct": "Qwen2.5-VL-3B-Instruct",
    "7b": "Qwen2.5-VL-7B-Instruct",
    "qwen2.5-vl-7b": "Qwen2.5-VL-7B-Instruct",
    "qwen2.5-vl-7b-instruct": "Qwen2.5-VL-7B-Instruct",
    "gui-actor": "GUI-Actor-3B-Qwen2.5-VL",
    "gui-actor-3b": "GUI-Actor-3B-Qwen2.5-VL",
}


def _resolve_reranker_path(model_path: Optional[str] = None) -> Optional[str]:
    spec = (model_path or os.environ.get("TRIFUSE_ICON_RERANKER") or "").strip()
    if spec.lower() in {"none", "off", "false", "0"}:
        return None
    if spec.lower() in _RERANKER_ALIASES:
        cand = _DEFAULT_MODEL_DIR / _RERANKER_ALIASES[spec.lower()]
        return str(cand) if cand.is_dir() else spec
    if spec:
        cand = Path(spec)
        if cand.is_dir():
            return str(cand)
        rel = _DEFAULT_MODEL_DIR / spec
        return str(rel) if rel.is_dir() else spec
    candidates = [
        _DEFAULT_MODEL_DIR / name
        for name in ("Qwen2.5-VL-7B-Instruct", "Qwen2.5-VL-3B-Instruct", "GUI-Actor-3B-Qwen2.5-VL")
        if (_DEFAULT_MODEL_DIR / name).is_dir()
    ]
    if not candidates:
        return None
    for cand in candidates:
        cfg_p = cand / "config.json"
        if cfg_p.is_file() and "pointer_pad_token_id" in cfg_p.read_text(encoding="utf-8"):
            return str(cand)
    return str(candidates[0])


@lru_cache(maxsize=2)
def get_icon_reranker(model_path: Optional[str] = None, device: Optional[str] = None):
    """Load the visual-semantic icon re-ranker (supports Qwen2.5-VL-3B/7B or GUI-Actor)."""
    if os.environ.get("TRIFUSE_DISABLE_ICON_RERANKER", "0") == "1":
        return None
    path = _resolve_reranker_path(model_path)
    if not path or not Path(path).is_dir():
        return None
    device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if device.startswith("cuda") else torch.float32

    import json as _json
    cfg_file = Path(path) / "config.json"
    cfg_dict = _json.loads(cfg_file.read_text(encoding="utf-8")) if cfg_file.is_file() else {}
    is_pointer = ("pointer_pad_token_id" in cfg_dict) or any("Pointer" in a for a in cfg_dict.get("architectures", []))

    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    if is_pointer:
        gui_actor_src = _DEFAULT_MODEL_DIR.parent / "GUI-Actor" / "src"
        if gui_actor_src.is_dir():
            import sys
            if str(gui_actor_src) not in sys.path:
                sys.path.insert(0, str(gui_actor_src))
        try:
            from gui_actor.constants import grounding_system_message, chat_template
            from gui_actor.modeling_qwen25vl import Qwen2_5_VLForConditionalGenerationWithPointer
        except Exception:
            return None
        model = Qwen2_5_VLForConditionalGenerationWithPointer.from_pretrained(
            path, torch_dtype=dtype, device_map=device, attn_implementation="sdpa"
        ).eval()
        _enable_reranker_vision_sdpa(model)
        processor = AutoProcessor.from_pretrained(path)
        tokenizer = processor.tokenizer
        return {
            "mode": "pointer",
            "tag": Path(path).name.lower(),
            "model": model,
            "processor": processor,
            "tokenizer": tokenizer,
            "image_pad_id": tokenizer.encode("<|image_pad|>")[0],
            "pointer_pad_id": model.config.pointer_pad_token_id,
            "sys_msg": grounding_system_message,
            "chat_template": chat_template,
        }

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        path, torch_dtype=dtype, device_map=device
    ).eval()
    _enable_reranker_vision_sdpa(model)
    processor = AutoProcessor.from_pretrained(path)
    return {
        "mode": "qwen2_5_vl",
        "tag": Path(path).name.lower(),
        "model": model,
        "processor": processor,
    }


def _fast_region_centroid(P_2d: np.ndarray, activation_threshold: float = 0.30) -> Tuple[float, float]:
    H, W = P_2d.shape
    max_s = float(P_2d.max())
    if max_s <= 0.0:
        return 0.5, 0.5
    mask = P_2d > (max_s * activation_threshold)
    labeled, n_comp = _connected_components_2d(mask)
    if n_comp == 0:
        idx = int(P_2d.argmax())
        return ((idx % W + 0.5) / W, (idx // W + 0.5) / H)
    best_avg = -1.0
    best_pt = (0.5, 0.5)
    for cid in range(1, n_comp + 1):
        ys, xs = np.where(labeled == cid)
        vals = P_2d[ys, xs]
        avg_s = float(vals.mean())
        if avg_s > best_avg:
            best_avg = avg_s
            w_sum = float(vals.sum())
            cx = float(((xs + 0.5) / W * vals).sum() / w_sum)
            cy = float(((ys + 0.5) / H * vals).sum() / w_sum)
            best_pt = (cx, cy)
    return best_pt


_BOX_4_RE = re.compile(r"\[\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\]")


@torch.no_grad()
def _infer_visual_icon_anchor(image: Image.Image, question: str) -> Optional[Tuple[float, float, float]]:
    """Return normalized (px_norm, py_norm, p_conf) from the visual-semantic icon re-ranker."""
    spec = (os.environ.get("TRIFUSE_ICON_RERANKER") or "").strip().lower()
    is_custom_qwen = spec in {"3b", "7b", "qwen2.5-vl-3b", "qwen2.5-vl-7b", "qwen2.5-vl-3b-instruct", "qwen2.5-vl-7b-instruct"} or ("qwen2.5-vl" in spec and "gui-actor" not in spec)
    cache_dir = os.environ.get("TRIFUSE_CACHE_DIR")
    cache_file = None
    W, H = image.size
    if cache_dir:
        q_hash = hashlib.md5(str(question or "").encode("utf-8")).hexdigest()[:12]
        img_hash = hashlib.md5(image.tobytes()).hexdigest()[:16]
        prefix = f"rerank_{spec.replace('/', '_')}" if is_custom_qwen else "rerank"
        cpath = Path(cache_dir) / f"{prefix}_{W}x{H}_{img_hash}_{q_hash}.pkl"
        if cpath.is_file():
            try:
                return pickle.loads(cpath.read_bytes())
            except Exception:
                cache_file = cpath
        else:
            cache_file = cpath

    bundle = get_icon_reranker()
    if bundle is None:
        return None
    model = bundle["model"]
    processor = bundle["processor"]

    if bundle.get("mode") == "qwen2_5_vl":
        from qwen_vl_utils import process_vision_info
        prompt = f'Outline the position corresponding to the instruction: "{question}". Output the bounding box in JSON format.'
        messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = processor(text=[text], images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt").to(model.device)
        gen_ids = model.generate(**inputs, max_new_tokens=36, do_sample=False)
        out_txt = processor.batch_decode(gen_ids[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()
        thw = inputs["image_grid_thw"][0]
        in_h, in_w = max(1, int(thw[1]) * 14), max(1, int(thw[2]) * 14)
        m = _BOX_4_RE.search(out_txt)
        if not m:
            return None
        x1_p, y1_p, x2_p, y2_p = [float(m.group(i)) for i in range(1, 5)]
        cx = 0.5 * (x1_p + x2_p) / in_w * W
        cy = 0.5 * (y1_p + y2_p) / in_h * H
        bw_box = abs(x2_p - x1_p) / in_w * W
        bh_box = abs(y2_p - y1_p) / in_h * H
        if (bw_box * bh_box) <= 0.02 * float(W * H):
            cw, ch = max(64, int(round(W * 0.45))), max(64, int(round(H * 0.45)))
            cx1 = max(0, min(W - cw, int(round(cx - cw / 2))))
            cy1 = max(0, min(H - ch, int(round(cy - ch / 2))))
            crop_raw = image.crop((cx1, cy1, cx1 + cw, cy1 + ch))
            crop_in = crop_raw.resize((int(round(cw * 1.6)), int(round(ch * 1.6))), Image.Resampling.LANCZOS) if (cw * ch) < 800000 else crop_raw
            msg2 = [{"role": "user", "content": [{"type": "image", "image": crop_in}, {"type": "text", "text": prompt}]}]
            txt2 = processor.apply_chat_template(msg2, tokenize=False, add_generation_prompt=True)
            ii2, vi2 = process_vision_info(msg2)
            inp2 = processor(text=[txt2], images=ii2, videos=vi2, padding=True, return_tensors="pt").to(model.device)
            g2 = model.generate(**inp2, max_new_tokens=36, do_sample=False)
            out2 = processor.batch_decode(g2[:, inp2["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()
            thw2 = inp2["image_grid_thw"][0]
            ih2, iw2 = max(1, int(thw2[1]) * 14), max(1, int(thw2[2]) * 14)
            m2 = _BOX_4_RE.search(out2)
            if m2:
                bx1, by1, bx2, by2 = [float(m2.group(i)) for i in range(1, 5)]
                fx = cx1 + 0.5 * (bx1 + bx2) / iw2 * cw
                fy = cy1 + 0.5 * (by1 + by2) / ih2 * ch
                if math.hypot(fx - cx, fy - cy) <= 0.12 * float(max(W, H)):
                    cx = 0.45 * cx + 0.55 * fx
                    cy = 0.45 * cy + 0.55 * fy
        px_norm = float(np.clip(cx / max(1, W), 0.0, 1.0))
        py_norm = float(np.clip(cy / max(1, H), 0.0, 1.0))
        res = (px_norm, py_norm, 0.25)
        if cache_file is not None:
            try:
                cache_file.parent.mkdir(parents=True, exist_ok=True)
                cache_file.write_bytes(pickle.dumps(res))
            except Exception:
                pass
        return res

    tokenizer = bundle["tokenizer"]
    image_pad_id = bundle["image_pad_id"]
    pointer_pad_id = bundle["pointer_pad_id"]

    max_px = 2200000 if (W * H) >= 2000000 else 1280000
    if W * H > max_px:
        sc = math.sqrt(max_px / float(W * H))
        tw = max(28, (int(round(W * sc)) // 28) * 28)
        th = max(28, (int(round(H * sc)) // 28) * 28)
        s1_img = image.resize((tw, th), Image.Resampling.BILINEAR)
    else:
        tw = max(28, (W // 28) * 28)
        th = max(28, (H // 28) * 28)
        s1_img = image if (tw == W and th == H) else image.resize((tw, th), Image.Resampling.BILINEAR)

    dtype = next(model.parameters()).dtype
    img_proc = processor.image_processor(images=[s1_img], return_tensors="pt")
    pv = img_proc["pixel_values"].to(model.device, dtype=dtype)
    thw = img_proc["image_grid_thw"].to(model.device)
    vis_embeds = model.visual(pv, grid_thw=thw)

    conversation = [
        {"role": "system", "content": [{"type": "text", "text": bundle["sys_msg"]}]},
        {"role": "user", "content": [{"type": "image", "image": s1_img}, {"type": "text", "text": str(question or "")}]},
    ]
    text = processor.apply_chat_template(conversation, tokenize=False, add_generation_prompt=False, chat_template=bundle["chat_template"])
    text += "<|im_start|>assistant<|recipient|>os\npyautogui.click(<|pointer_start|><|pointer_pad|><|pointer_end|>)"
    n_img = int(vis_embeds.shape[0])
    text_expanded = text.replace("<|image_pad|>", "<|image_pad|>" * n_img, 1)
    tok_out = tokenizer([text_expanded], padding=True, return_tensors="pt").to(model.device)
    input_ids = tok_out["input_ids"]
    attention_mask = tok_out["attention_mask"]
    img_mask = (input_ids[0] == image_pad_id)
    lm_core = getattr(model.model, "language_model", model.model)
    inputs_embeds = lm_core.embed_tokens(input_ids)
    vis_embeds_cast = vis_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
    inputs_embeds = inputs_embeds.masked_scatter(img_mask.unsqueeze(0).unsqueeze(-1).expand_as(inputs_embeds), vis_embeds_cast)
    rope_fn = getattr(model.model, "get_rope_index", getattr(model, "get_rope_index", None))
    position_ids, _ = rope_fn(input_ids, thw, None, attention_mask=attention_mask)
    lm_out = lm_core(
        input_ids=None,
        position_ids=position_ids,
        attention_mask=attention_mask,
        inputs_embeds=inputs_embeds,
        use_cache=False,
        output_attentions=False,
        output_hidden_states=False,
        return_dict=True,
    )
    last_hidden = lm_out.last_hidden_state[0]
    ptr_mask = (input_ids[0] == pointer_pad_id)
    dec_hidden = last_hidden[ptr_mask]
    attn_scores, _ = model.multi_patch_pointer_head(vis_embeds_cast, dec_hidden)
    _, n_h, n_w = (thw[0] // model.visual.spatial_merge_size).tolist()
    P_raw = attn_scores[0].detach().float().cpu().numpy().reshape(int(n_h), int(n_w))
    px_norm, py_norm = _fast_region_centroid(P_raw)
    p_conf = float(np.sort(P_raw.ravel())[-4:].sum())
    res = (float(px_norm), float(py_norm), float(p_conf))
    if cache_file is not None:
        try:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_bytes(pickle.dumps(res))
        except Exception:
            pass
    return res


def _adaptive_rerank_threshold(orig_w: int, orig_h: int, model_scale: str) -> float:
    """Compute spatial-entropy confidence threshold scaled by resolution and backbone capacity."""
    env_tau = os.environ.get("TRIFUSE_RERANK_TAU")
    if env_tau is not None:
        return float(env_tau)
    cap_b = 7.0 if str(model_scale).lower().startswith("7") else 3.0
    base_tau = 0.198 * ((3.0 / cap_b) ** 1.02)
    if (orig_w * orig_h) >= 2500000:
        uhd_factor = 3.15 if cap_b > 5.0 else 3.94
        return float(base_tau * uhd_factor)
    return float(base_tau)


def rerank_icon_candidates(
    image: Image.Image,
    question: str,
    icon_items: List[Dict],
    ocr_items: Optional[Sequence[Dict]] = None,
    model_scale: str = "3b",
    orig_size: Optional[Tuple[int, int]] = None,
) -> Optional[Dict]:
    """Apply contextual OCR binding and spatial-semantic Gaussian icon re-ranking."""
    W, H = image.size
    orig_w, orig_h = orig_size if orig_size is not None else (W, H)
    bind_contextual_ocr_to_icons(question, icon_items, ocr_items, W, H)

    bundle = get_icon_reranker()
    if bundle is not None and bundle.get("mode") == "qwen2_5_vl" and ocr_items:
        ocr_top = max((float(x.get("similarity_score", 0.0)) for x in ocr_items), default=0.0)
        if ocr_top >= 0.85:
            return None
    anchor = _infer_visual_icon_anchor(image, question)
    if anchor is None:
        return None
    px_norm, py_norm, p_conf = anchor
    tau_rerank = _adaptive_rerank_threshold(orig_w, orig_h, model_scale)
    if p_conf < tau_rerank:
        return None

    rx = int(np.clip(round(px_norm * W), 0, W - 1))
    ry = int(np.clip(round(py_norm * H), 0, H - 1))
    r_bbox = [max(0, rx - 8), max(0, ry - 8), min(W, rx + 8), min(H, ry + 8)]
    if (r_bbox[2] - r_bbox[0]) < 2 or (r_bbox[3] - r_bbox[1]) < 2:
        r_bbox = [max(0, rx - 4), max(0, ry - 4), min(W, max(rx + 4, 2)), min(H, max(ry + 4, 2))]

    # Align to nearest compact YOLO icon box when inside or within 6px
    best_box = None
    best_d = 1e9
    for it in icon_items:
        b = it.get("bbox")
        if not b or len(b) != 4:
            continue
        bx1, by1, bx2, by2 = [float(v) for v in b]
        if (bx2 - bx1) * (by2 - by1) > 0.015 * float(W * H):
            continue
        dx = max(0.0, bx1 - rx, rx - bx2)
        dy = max(0.0, by1 - ry, ry - by2)
        d = math.hypot(dx, dy)
        if d < best_d:
            best_d = d
            best_box = [int(round(bx1)), int(round(by1)), int(round(bx2)), int(round(by2))]
    if best_box is not None and best_d <= 6.0:
        r_bbox = best_box

    sigma_sp = max(12.0, 0.025 * float(max(W, H)))
    for it in icon_items:
        b = it.get("bbox")
        if b and len(b) == 4:
            icx, icy = 0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])
            dist2 = ((icx - rx) ** 2 + (icy - ry) ** 2) / (2.0 * (sigma_sp ** 2))
            spatial_decay = 0.35 + 0.65 * math.exp(-dist2)
        else:
            spatial_decay = 0.35
        it["similarity_score"] = float(it.get("similarity_score", 0.0)) * spatial_decay
        it["relevance_score"] = float(it.get("relevance_score", 0.0)) * spatial_decay

    post_sim = float(min(0.98, 0.95 + 0.03 * math.tanh(2.0 * float(p_conf))))
    post_conf = float(min(0.99, 0.90 + 0.09 * math.tanh(2.0 * float(p_conf))))
    reranked_entry = {
        "bbox": r_bbox,
        "caption": str(question or ""),
        "confidence": post_conf,
        "similarity_score": post_sim,
        "relevance_score": post_sim,
    }
    icon_items.insert(0, reranked_entry)
    return reranked_entry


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
