"""OCR and icon-caption heatmap extraction for Trifuse."""
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image

_BGE_MODEL = None
_STOPWORDS = {
    "a", "an", "the", "this", "that", "these", "those", "to", "of", "in",
    "on", "at", "by", "for", "with", "from", "into", "onto", "and", "or",
    "is", "are", "be", "as", "it", "its", "please", "can", "you", "i",
    "want", "need", "would", "like", "click", "tap", "press", "select",
    "choose", "open", "find", "locate", "go", "goto", "turn", "switch",
    "my", "your", "our",
}

_ACTION_TARGET_WORDS = {
    "minimize", "maximize", "close", "save", "delete", "remove", "refresh",
    "reload", "download", "upload", "share", "print", "search", "zoom",
    "undo", "redo", "copy", "paste", "cut", "edit", "add", "new", "back",
    "forward", "settings", "play", "pause", "stop", "mute", "contact",
    "subscribe", "comment", "reply", "replay", "hide", "export", "import",
    "cart", "star", "fork", "follow", "bookmark", "favourite", "favorite",
}

_CONTAINER_CONTEXT_NOUNS = {
    "window", "file", "page", "webpage", "website", "app", "application",
    "document", "program", "screen", "tab", "item", "folder", "dialog",
    "browser", "player", "editor", "viewer", "image", "photo", "video",
    "menu", "bar", "box", "panel",
}

_ICON_SYNONYM_MAP = {
    "minimize": ["minimize", "minus", "line", "hide"],
    "maximize": ["maximize", "fullscreen", "expand"],
    "close": ["close", "cross", "cancel", "exit"],
    "save": ["save", "floppy", "disk"],
    "add": ["add", "plus", "new", "create"],
    "new": ["add", "plus", "new"],
    "favourite": ["star", "favorite", "favourite", "bookmark", "heart"],
    "favorite": ["star", "favorite", "favourite", "bookmark", "heart"],
    "bookmark": ["bookmark", "star", "favorite"],
    "account": ["user profile", "person", "user", "account", "avatar", "profile"],
    "profile": ["user profile", "person", "profile", "user", "avatar"],
    "personal": ["user profile", "person", "profile", "user", "account"],
    "settings": ["settings", "gear", "cog", "configure", "preferences"],
    "setting": ["settings", "gear", "cog", "preferences"],
    "search": ["search", "magnifying glass", "find"],
    "menu": ["menu", "navigation", "list", "three lines", "more", "options"],
    "home": ["home", "house", "homepage"],
    "homepage": ["home", "house", "homepage"],
    "delete": ["delete", "trash", "bin", "remove"],
    "refresh": ["refresh", "reload", "sync"],
    "reload": ["refresh", "reload", "sync"],
    "download": ["download", "down arrow"],
    "upload": ["upload", "up arrow"],
    "share": ["share", "send", "forward", "export"],
    "edit": ["edit", "pencil", "pen", "write"],
    "copy": ["copy", "clipboard", "duplicate"],
    "notification": ["notifications", "notification", "bell", "reminder"],
    "reminder": ["notifications", "notification", "bell", "reminder"],
    "voice": ["volume", "speaker", "sound", "audio", "microphone", "voice", "mute"],
    "volume": ["volume", "speaker", "sound", "audio", "mute"],
    "sound": ["volume", "speaker", "sound", "audio", "mute"],
    "mute": ["mute", "volume", "speaker", "audio"],
    "language": ["language", "translate", "globe"],
    "translate": ["translate", "language", "globe"],
    "input": ["keyboard", "input", "language"],
    "network": ["network", "wifi", "internet", "signal"],
    "internet": ["internet", "network", "wifi", "signal"],
    "wifi": ["wifi", "network", "internet", "signal"],
    "filter": ["filter", "funnel", "sliders"],
}


def _normalize_heatmap(hm: np.ndarray) -> np.ndarray:
    hm = np.nan_to_num(np.asarray(hm, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if hm.max() > hm.min() + 1e-8:
        hm = (hm - hm.min()) / (hm.max() - hm.min() + 1e-8)
    else:
        hm = np.zeros_like(hm, dtype=np.float32)
    return hm


def _filter_scored_results(
    scored_results: Sequence[Dict],
    min_similarity: float,
    min_relevance: float,
    top_k: Optional[int],
) -> List[Dict]:
    filtered = [
        item for item in scored_results
        if float(item.get("similarity_score", 0.0)) >= float(min_similarity)
        and float(item.get("relevance_score", 0.0)) >= float(min_relevance)
    ]
    filtered.sort(key=lambda item: float(item.get("relevance_score", 0.0)), reverse=True)
    if top_k is not None and int(top_k) > 0:
        filtered = filtered[: int(top_k)]
    return filtered


def _topk_stats(vals: Sequence[float], k: int = 3) -> Tuple[float, float]:
    if not vals:
        return 0.0, 0.0
    arr = np.asarray(vals, dtype=np.float32)
    arr.sort()
    top = arr[-k:] if arr.size >= k else arr
    return float(top.max()), float(top.mean())


def _heatmap_peakedness(hm: np.ndarray, eps: float = 1e-8) -> float:
    h = np.asarray(hm, dtype=np.float32)
    if h.max() <= h.min() + eps:
        return 0.0
    p = _normalize_heatmap(h)
    p = p / (p.sum() + eps)
    entropy = -(p * np.log(p + eps)).sum()
    entropy_max = np.log(p.size + eps)
    return float((h.max() / (h.mean() + eps)) + (1.0 - entropy / (entropy_max + eps)))


def _get_bge_model(model_name_or_path: Optional[str] = None):
    global _BGE_MODEL
    if _BGE_MODEL is None:
        from pathlib import Path
        from sentence_transformers import SentenceTransformer

        default_bge = Path(__file__).resolve().parents[2] / "model" / "bge-m3"
        path = os.environ.get("BGE_MODEL_PATH") or model_name_or_path or (str(default_bge) if default_bge.is_dir() else "BAAI/bge-m3")
        _BGE_MODEL = SentenceTransformer(path)
    return _BGE_MODEL


def _extract_keyword_phrase(question: str) -> str:
    all_words = re.findall(r"[A-Za-z0-9_+-]+", str(question))
    words = [w for w in all_words if w.lower() not in _STOPWORDS]
    if not words:
        words = [w for w in all_words if w.lower() not in {"a", "an", "the", "this", "that", "to", "of", "in", "on", "for"}]
    return " ".join(words).strip()


def _expand_icon_synonyms(question: str) -> List[str]:
    q_words = [w.lower() for w in re.findall(r"[A-Za-z0-9_+-]+", str(question or "")) if w.lower() not in _STOPWORDS and len(w) >= 2]
    # Expand common UI glyph synonyms only for generic icon actions without domain-specific qualifiers.
    non_generic = [w for w in q_words if w not in _ICON_SYNONYM_MAP and w not in _CONTAINER_CONTEXT_NOUNS and w not in {"check", "view", "use", "set", "tap", "adjust", "change"}]
    if len(non_generic) >= 1:
        return []
    expanded: List[str] = []
    seen = set()
    for w in q_words:
        for syn in _ICON_SYNONYM_MAP.get(w, ()):
            sl = syn.lower()
            if sl not in seen:
                seen.add(sl)
                expanded.append(syn)
    return expanded


def _query_texts(filtered_query_tokens: Optional[Sequence[str]], question: str, include_icon_synonyms: bool = False) -> List[str]:
    q_clean = str(question or "").strip()
    anchors: List[str] = []
    if q_clean:
        anchors.append(q_clean)
    for quoted in re.findall(r'["\x27\u201c\u201d\u2018\u2019]([^"\x27\u201c\u201d\u2018\u2019]{1,64})["\x27\u201c\u201d\u2018\u2019]', q_clean):
        qs = quoted.strip()
        if qs and qs.lower() not in {a.lower() for a in anchors}:
            anchors.append(qs)
    kw_phrase = _extract_keyword_phrase(q_clean)
    if kw_phrase and kw_phrase.lower() != q_clean.lower():
        anchors.append(kw_phrase)
    kw_words = [w for w in re.findall(r"[A-Za-z0-9_+-]+", kw_phrase) if len(w) >= 2]
    tok_list = []
    for t in (filtered_query_tokens or []):
        s = str(t).strip()
        if s and s.lower() not in _STOPWORDS and len(s) >= 2:
            tok_list.append(s)
    if tok_list:
        joined = " ".join(tok_list)
        if joined.lower() not in {a.lower() for a in anchors}:
            anchors.append(joined)
        if len(kw_words) <= 1:
            for tok in tok_list:
                if tok.lower() not in {a.lower() for a in anchors}:
                    anchors.append(tok)
        else:
            for tok in tok_list:
                tl = tok.lower()
                if (tl in _ACTION_TARGET_WORDS or tl not in _CONTAINER_CONTEXT_NOUNS) and tl not in {a.lower() for a in anchors}:
                    anchors.append(tok)
    for w in kw_words:
        wl = w.lower()
        if wl not in _CONTAINER_CONTEXT_NOUNS and wl not in {a.lower() for a in anchors}:
            anchors.append(w)
    if include_icon_synonyms:
        for syn in _expand_icon_synonyms(q_clean):
            if syn.lower() not in {a.lower() for a in anchors}:
                anchors.append(syn)
    return anchors or [q_clean]


def _lexical_overlap_bonus(question: str, candidate: str, is_caption: bool = False) -> float:
    q_low = str(question or "").lower().strip()
    c_low = str(candidate or "").lower().strip()
    if not q_low or not c_low:
        return 0.0
    if len(re.sub(r"[^a-z0-9]+", "", c_low)) == 0:
        return -0.25
    kw_low = _extract_keyword_phrase(q_low).lower()
    kw_words = [w for w in re.findall(r"[a-z0-9]+", kw_low) if len(w) >= 2]
    q_words = [w for w in re.findall(r"[a-z0-9]+", q_low) if w not in _STOPWORDS and len(w) >= 2]
    c_words = [w for w in re.findall(r"[a-z0-9]+", c_low) if w not in _STOPWORDS and len(w) >= 2]
    all_c_words = set(re.findall(r"[a-z0-9]+", c_low))
    if not q_words or not (c_words or all_c_words):
        return 0.0
    q_set, c_set = set(q_words), set(c_words) if c_words else all_c_words
    q_actions = q_set & _ACTION_TARGET_WORDS

    # When the instruction specifies an action on a generic UI container, penalize candidates matching only the container noun.
    if q_actions and len(q_set) >= 2 and not (c_set & q_actions):
        matched = q_set & c_set
        if matched and matched.issubset(_CONTAINER_CONTEXT_NOUNS):
            return -0.18
        if len(c_set) == 1 and next(iter(c_set)) == q_words[-1] and q_words[0] in _ACTION_TARGET_WORDS:
            return -0.15

    # Exact or whole-word phrase match at token boundaries.
    if kw_low:
        if c_low == kw_low:
            return 0.16
        if len(kw_words) >= 2 and kw_low in c_low:
            return 0.16
        if len(kw_words) == 1 and kw_words[0] in all_c_words and len(all_c_words) <= 3:
            return 0.14

    matched_content = q_set & c_set
    if len(q_set) >= 2 and len(matched_content) >= 2:
        return 0.18 + 0.04 * min(2, len(matched_content) - 2)

    if is_caption:
        syns = _expand_icon_synonyms(q_low)
        for syn in syns:
            syn_l = syn.lower()
            syn_w = set(re.findall(r"[a-z0-9]+", syn_l))
            if c_low == syn_l or (len(syn_w) >= 2 and syn_w.issubset(all_c_words)):
                return 0.15
            if len(syn_w) == 1 and next(iter(syn_w)) in all_c_words and len(all_c_words) <= 3:
                return 0.12

    overlap = len(matched_content) / float(max(1, len(q_set)))
    if q_actions and (c_set & q_actions):
        overlap = max(overlap, 0.75)
    return 0.12 * float(overlap)


def _clean_candidate_text(text: str) -> str:
    s = str(text or "").strip()
    if not s:
        return ""
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", s)
    words = s.split()
    dedup = []
    for w in words:
        if not dedup or dedup[-1].lower() != w.lower():
            dedup.append(w)
    return " ".join(dedup)


def _semantic_scores(
    question: str,
    candidate_texts: Sequence[str],
    filtered_query_tokens: Optional[Sequence[str]],
    is_caption: bool = False,
) -> np.ndarray:
    if not candidate_texts:
        return np.zeros((0,), dtype=np.float32)
    from sentence_transformers.util import cos_sim

    cleaned_candidates = [_clean_candidate_text(c) if is_caption else str(c or "") for c in candidate_texts]
    anchors = _query_texts(filtered_query_tokens, question, include_icon_synonyms=is_caption)
    model = _get_bge_model()
    embeddings = model.encode(list(anchors) + list(cleaned_candidates), convert_to_tensor=True)
    anchor_emb = embeddings[: len(anchors)]
    cand_emb = embeddings[len(anchors) :]
    sims = cos_sim(cand_emb, anchor_emb).detach().cpu().numpy().astype(np.float32)
    full_sim = sims[:, 0]
    best_anchor_sim = sims.max(axis=1)
    blended = (0.52 * full_sim + 0.48 * best_anchor_sim) if is_caption else (0.60 * full_sim + 0.40 * best_anchor_sim)
    bonuses = np.asarray([_lexical_overlap_bonus(question, c, is_caption=is_caption) for c in cleaned_candidates], dtype=np.float32)
    return np.clip(blended + bonuses, -1.0, 1.0).astype(np.float32)


def _load_image(image) -> Image.Image:
    if isinstance(image, str):
        return Image.open(image).convert("RGB")
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    return Image.fromarray(image).convert("RGB")


def _bbox_to_xyxy(bbox) -> Optional[Tuple[int, int, int, int]]:
    try:
        if isinstance(bbox, np.ndarray):
            bbox = bbox.tolist()
        if len(bbox) == 4 and isinstance(bbox[0], (list, tuple, np.ndarray)):
            xs = [float(p[0]) for p in bbox]
            ys = [float(p[1]) for p in bbox]
            x1, x2 = min(xs), max(xs)
            y1, y2 = min(ys), max(ys)
        else:
            x1, y1, x2, y2 = [float(v) for v in bbox]
        return int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))
    except Exception:
        return None


def _clip_bbox(bbox: Tuple[int, int, int, int], width: int, height: int) -> Optional[Tuple[int, int, int, int]]:
    x1, y1, x2, y2 = bbox
    x1 = max(0, min(width - 1, int(x1)))
    y1 = max(0, min(height - 1, int(y1)))
    x2 = max(x1 + 1, min(width, int(x2)))
    y2 = max(y1 + 1, min(height, int(y2)))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def _project_regions_to_grid(
    width: int,
    height: int,
    grid_shape: Tuple[int, int],
    scored_results: Sequence[Dict],
    is_caption: bool = False,
) -> np.ndarray:
    """Project region relevance to the visual patch grid with center-weighted Gaussian peaking."""
    grid_h, grid_w = int(grid_shape[0]), int(grid_shape[1])
    heatmap = np.zeros((grid_h, grid_w), dtype=np.float32)
    if not scored_results:
        return heatmap
    cell_w = float(width) / float(max(grid_w, 1))
    cell_h = float(height) / float(max(grid_h, 1))
    cell_area = max(1.0, cell_w * cell_h)
    raw_scores = [max(0.0, float(it.get("relevance_score", it.get("similarity_score", 0.0)))) for it in scored_results]
    max_score = max(raw_scores) if raw_scores else 0.0
    if max_score <= 1e-6:
        return heatmap
    baseline = float(np.median(raw_scores)) if len(raw_scores) > 3 else 0.0

    for item in scored_results:
        bbox = _clip_bbox(tuple(item["bbox"]), width, height)
        if bbox is None:
            continue
        raw_s = max(0.0, float(item.get("relevance_score", item.get("similarity_score", 0.0))))
        rel_cutoff = max(0.42, max_score * 0.65) if is_caption else max(0.45, max_score * 0.70)
        if raw_s < rel_cutoff:
            continue
        rel_norm = max(0.0, (raw_s - 0.5 * baseline) / (max_score - 0.5 * baseline + 1e-8))
        score = float((rel_norm ** (1.35 if is_caption else 1.55)) * raw_s)
        if score <= 1e-6:
            continue
        x1, y1, x2, y2 = bbox
        box_w = max(1.0, float(x2 - x1))
        box_h = max(1.0, float(y2 - y1))
        box_area = box_w * box_h
        norm_area = min(cell_area, max(box_area, 0.25 * cell_area)) if is_caption else cell_area
        box_cx = 0.5 * (x1 + x2)
        box_cy = 0.5 * (y1 + y2)
        box_rx = max(cell_w, 0.5 * box_w)
        box_ry = max(cell_h, 0.5 * box_h)
        gx1 = max(0, int(np.floor(x1 / cell_w)))
        gy1 = max(0, int(np.floor(y1 / cell_h)))
        gx2 = min(grid_w - 1, int(np.floor((x2 - 1) / cell_w)))
        gy2 = min(grid_h - 1, int(np.floor((y2 - 1) / cell_h)))
        for gy in range(gy1, gy2 + 1):
            cy1 = gy * cell_h
            cy2 = (gy + 1) * cell_h
            overlap_h = max(0.0, min(y2, cy2) - max(y1, cy1))
            cell_cy = 0.5 * (cy1 + cy2)
            for gx in range(gx1, gx2 + 1):
                cx1 = gx * cell_w
                cx2 = (gx + 1) * cell_w
                overlap_w = max(0.0, min(x2, cx2) - max(x1, cx1))
                overlap = overlap_w * overlap_h
                if overlap > 0.0:
                    cell_cx = 0.5 * (cx1 + cx2)
                    dist2 = ((cell_cx - box_cx) / box_rx) ** 2 + ((cell_cy - box_cy) / box_ry) ** 2
                    center_kernel = float(np.exp(-0.35 * dist2))
                    overlap_ratio = min(1.0, float(overlap / (norm_area + 1e-8)))
                    val = score * overlap_ratio * (0.75 + 0.25 * center_kernel)
                    if val > heatmap[gy, gx]:
                        heatmap[gy, gx] = val
                    elif not is_caption:
                        heatmap[gy, gx] += 0.20 * val
        if is_caption:
            gcx = min(grid_w - 1, max(0, int(np.floor(box_cx / cell_w))))
            gcy = min(grid_h - 1, max(0, int(np.floor(box_cy / cell_h))))
            if score > heatmap[gcy, gcx]:
                heatmap[gcy, gcx] = score
    return _normalize_heatmap(heatmap)


def _parse_paddle_result(result) -> Tuple[List[str], List[Tuple[int, int, int, int]], List[float]]:
    if not result:
        return [], [], []
    first = result[0]
    if first is None:
        return [], [], []
    if isinstance(first, dict):
        texts = first.get("rec_texts", None)
        if texts is None:
            texts = first.get("texts", [])
        boxes = first.get("rec_boxes", None)
        if boxes is None:
            boxes = first.get("dt_polys", None)
        if boxes is None:
            boxes = first.get("boxes", [])
        scores = first.get("rec_scores", None)
        if scores is None:
            scores = first.get("scores", [1.0] * len(texts))
    else:
        texts, boxes, scores = [], [], []
        for item in first:
            if item and len(item) >= 2:
                boxes.append(item[0])
                rec = item[1]
                texts.append(rec[0] if isinstance(rec, (list, tuple)) else rec)
                scores.append(rec[1] if isinstance(rec, (list, tuple)) and len(rec) > 1 else 1.0)
    parsed_texts, parsed_boxes, parsed_scores = [], [], []
    for text, box, score in zip(texts, boxes, scores):
        xyxy = _bbox_to_xyxy(box)
        if xyxy is None:
            continue
        parsed_texts.append(str(text) if text is not None else "")
        parsed_boxes.append(xyxy)
        parsed_scores.append(float(score) if score is not None else 0.0)
    return parsed_texts, parsed_boxes, parsed_scores


def ocr_heatmap(
    ocr,
    image,
    question: str,
    filtered_query_tokens: Optional[Sequence[str]],
    grid_shape: Tuple[int, int],
    return_meta: bool = True,
    min_similarity: float = 0.56,
    min_relevance: float = 0.15,
    top_k: Optional[int] = 8,
):
    img = _load_image(image)
    width, height = img.size
    cache_dir = os.environ.get("TRIFUSE_CACHE_DIR")
    cache_file = None
    if cache_dir:
        import hashlib, pickle
        h = hashlib.md5(img.tobytes()).hexdigest()
        cpath = Path(cache_dir) / f"ocr_{width}x{height}_{h}.pkl"
        if cpath.is_file():
            try:
                texts, boxes, confidences = pickle.loads(cpath.read_bytes())
                cache_file = "loaded"
            except Exception:
                cache_file = cpath
        else:
            cache_file = cpath
    if cache_file != "loaded":
        if callable(ocr) and not hasattr(ocr, 'predict') and not hasattr(ocr, 'ocr'):
            ocr = ocr()
        ocr_input = np.asarray(img)
        result = list(ocr.predict(ocr_input)) if hasattr(ocr, 'predict') else ocr.ocr(ocr_input, cls=False)
        texts, boxes, confidences = _parse_paddle_result(result)
        if cache_file is not None:
            try:
                cache_file.parent.mkdir(parents=True, exist_ok=True)
                cache_file.write_bytes(pickle.dumps((texts, boxes, confidences)))
            except Exception:
                pass
    sims = _semantic_scores(question, texts, filtered_query_tokens, is_caption=False)

    scored_results = []
    for text, bbox, conf, sim in zip(texts, boxes, confidences, sims):
        rel = max(float(sim), 0.0) * (0.3 + 0.7 * float(conf))
        scored_results.append({
            "text": text,
            "bbox": [int(v) for v in bbox],
            "confidence": float(conf),
            "similarity_score": float(sim),
            "relevance_score": rel,
        })
    kept_results = _filter_scored_results(scored_results, min_similarity, min_relevance, top_k)
    heatmap = _project_regions_to_grid(width, height, grid_shape, kept_results, is_caption=False)
    if not return_meta:
        return heatmap, kept_results
    vals = [float(x["relevance_score"]) for x in scored_results]
    kept_vals = [float(x["relevance_score"]) for x in kept_results]
    top_sim, mean_topk = _topk_stats(vals)
    meta = {
        "peak": float(heatmap.max()),
        "peakedness": _heatmap_peakedness(heatmap),
        "top_sim": top_sim,
        "mean_topk_sim": mean_topk,
        "num_spans": len(scored_results),
        "num_kept": len(kept_results),
        "kept_top_sim": max(kept_vals) if kept_vals else 0.0,
        "query_tokens": _query_texts(filtered_query_tokens, question, include_icon_synonyms=False),
        "all_results": scored_results,
    }
    return heatmap, kept_results, meta


def _get_caption_predictions(
    image: Image.Image,
    yolo_model_path: Optional[str],
    caption_model_name: str,
    caption_model_path: Optional[str],
    min_area: int,
) -> Tuple[List[Tuple[int, int, int, int]], List[float], List[str]]:
    cache_dir = os.environ.get("TRIFUSE_CACHE_DIR")
    cache_file = None
    if cache_dir:
        import hashlib, pickle
        w, h_img = image.size
        digest = hashlib.md5(image.tobytes()).hexdigest()
        cpath = Path(cache_dir) / f"cap_{w}x{h_img}_{min_area}_{digest}.pkl"
        if cpath.is_file():
            try:
                return pickle.loads(cpath.read_bytes())
            except Exception:
                cache_file = cpath
        else:
            cache_file = cpath
    from .icon_models import (
        _batch_generate_captions,
        _crop_images_by_bboxes,
        _detect_boxes_yolo,
        get_caption_model_processor,
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    img_array = np.array(image)
    bbox_list, conf_list = _detect_boxes_yolo(image, yolo_model_path, min_area=min_area)
    if not bbox_list:
        return [], [], []
    mp = get_caption_model_processor(caption_model_name, caption_model_path, device)
    caption_model, processor = mp["model"], mp["processor"]
    crops = _crop_images_by_bboxes(img_array, bbox_list, size=64)
    if not crops:
        return [], [], []
    captions = _batch_generate_captions(crops, caption_model, processor, device, caption_model_name)
    if cache_file is not None:
        try:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_bytes(pickle.dumps((bbox_list, conf_list, captions)))
        except Exception:
            pass
    return bbox_list, conf_list, captions


def caption_heatmap(
    image,
    question: str,
    filtered_query_tokens: Optional[Sequence[str]],
    grid_shape: Tuple[int, int],
    yolo_model_path: Optional[str] = None,
    caption_model_name: str = "florence2",
    caption_model_path: Optional[str] = None,
    return_meta: bool = True,
    min_area: int = 64,
    min_similarity: float = 0.52,
    min_relevance: float = 0.15,
    top_k: Optional[int] = 8,
    ocr_results: Optional[Sequence[Dict]] = None,
    model_scale: str = "3b",
    orig_size: Optional[Tuple[int, int]] = None,
    enable_rerank: bool = True,
    carried_items: Optional[Sequence[Dict]] = None,
):
    from .icon_models import clean_and_filter_caption, rerank_icon_candidates

    img = _load_image(image)
    width, height = img.size
    if (not enable_rerank) and carried_items and any(float(x.get("similarity_score", 0.0)) >= 0.85 for x in carried_items):
        boxes, confidences, captions = [], [], []
    else:
        boxes, confidences, captions = _get_caption_predictions(
            img,
            yolo_model_path,
            caption_model_name,
            caption_model_path,
            min_area,
        )
    cleaned_caps = []
    noise_weights = []
    for cap in captions:
        c_txt, n_w = clean_and_filter_caption(cap)
        cleaned_caps.append(c_txt if c_txt else cap)
        noise_weights.append(n_w)

    sims = _semantic_scores(question, cleaned_caps, filtered_query_tokens, is_caption=True) if boxes else []

    scored_results = []
    for bbox, caption, conf, sim, n_w in zip(boxes, cleaned_caps, confidences, sims, noise_weights):
        adj_sim = float(sim) * float(n_w)
        conf_factor = 0.75 + 0.25 * min(1.0, float(conf) / 0.50)
        rel = max(adj_sim, 0.0) * conf_factor
        scored_results.append({
            "bbox": [int(v) for v in bbox],
            "caption": caption,
            "confidence": float(conf),
            "similarity_score": adj_sim,
            "relevance_score": rel,
        })

    if enable_rerank:
        rerank_icon_candidates(
            img,
            question,
            scored_results,
            ocr_items=ocr_results,
            model_scale=model_scale,
            orig_size=orig_size,
        )
    elif carried_items:
        has_strong_carry = any(float(x.get("similarity_score", 0.0)) >= 0.85 for x in carried_items)
        if has_strong_carry:
            for it in scored_results:
                it["similarity_score"] = float(it.get("similarity_score", 0.0)) * 0.35
                it["relevance_score"] = float(it.get("relevance_score", 0.0)) * 0.35
        sx_c = (float(width) / float(max(1, orig_size[0]))) if orig_size else 1.0
        sy_c = (float(height) / float(max(1, orig_size[1]))) if orig_size else 1.0
        for c_it in reversed(list(carried_items)):
            item_copy = dict(c_it)
            b_c = item_copy.get("bbox")
            if b_c and len(b_c) == 4 and (abs(sx_c - 1.0) > 1e-4 or abs(sy_c - 1.0) > 1e-4):
                item_copy["bbox"] = [
                    int(round(b_c[0] * sx_c)),
                    int(round(b_c[1] * sy_c)),
                    int(round(b_c[2] * sx_c)),
                    int(round(b_c[3] * sy_c)),
                ]
            scored_results.insert(0, item_copy)

    if not scored_results:
        heatmap = np.zeros((int(grid_shape[0]), int(grid_shape[1])), dtype=np.float32)
        empty = []
        return (heatmap, empty, None) if return_meta else (heatmap, empty)

    kept_results = _filter_scored_results(scored_results, min_similarity, min_relevance, top_k)
    heatmap = _project_regions_to_grid(width, height, grid_shape, kept_results, is_caption=True)
    if not return_meta:
        return heatmap, kept_results
    vals = [float(x["relevance_score"]) for x in scored_results]
    kept_vals = [float(x["relevance_score"]) for x in kept_results]
    top_sim, mean_topk = _topk_stats(vals)
    meta = {
        "peak": float(heatmap.max()),
        "peakedness": _heatmap_peakedness(heatmap),
        "top_sim": top_sim,
        "mean_topk_sim": mean_topk,
        "num_regions": len(scored_results),
        "num_kept": len(kept_results),
        "kept_top_sim": max(kept_vals) if kept_vals else 0.0,
        "query_tokens": _query_texts(filtered_query_tokens, question, include_icon_synonyms=True),
        "all_results": scored_results,
    }
    return heatmap, kept_results, meta
