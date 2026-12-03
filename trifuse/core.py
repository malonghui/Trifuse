"""Trifuse inference: attention, spatial anchors, CS fusion and refinement."""
import os
import string
import torch
from torch import nn
import numpy as np
from PIL import Image
import torch.nn.functional as F
from trifuse.attention_utils import _to_np, _nearest_hw_from_tokens
from trifuse.heatmap_utils import stabilize_gui_heatmap, _otsu_threshold, _connected_components, _scale_bbox
from trifuse.modal_heatmaps import caption_heatmap, ocr_heatmap
ocr = None


def get_ocr_engine():
    """Load PP-OCRv4 through either PaddleOCR 2.x or 3.x."""
    global ocr
    if ocr is None:
        from importlib.metadata import version
        from paddleocr import PaddleOCR
        major = int(version('paddleocr').split('.')[0])
        lang = os.environ.get('TRIFUSE_OCR_LANG', 'en')
        device = os.environ.get('TRIFUSE_OCR_DEVICE', 'cpu')
        threshold = float(os.environ.get('TRIFUSE_OCR_TEXT_DET_THRESH', '0.3'))
        if major >= 3:
            ocr = PaddleOCR(
                lang=lang, ocr_version='PP-OCRv4', device=device,
                precision=os.environ.get('TRIFUSE_OCR_PRECISION', 'fp32'),
                enable_mkldnn=False, use_doc_orientation_classify=False,
                use_doc_unwarping=False, use_textline_orientation=False,
                text_det_thresh=threshold,
            )
        else:
            ocr = PaddleOCR(
                lang=lang, ocr_version='PP-OCRv4',
                use_gpu=device.startswith(('gpu', 'cuda')),
                use_angle_cls=False, det_db_thresh=threshold,
                enable_mkldnn=False, show_log=False,
            )
    return ocr


class Trifuse(nn.Module):

    def __init__(self, qwen_vl_model, qwen_vl_processor):
        super().__init__()
        self.model = qwen_vl_model
        self.processor = qwen_vl_processor
        if hasattr(self.model, 'config'):
            self.model.config.attn_implementation = 'eager'
            self.model.config.output_attentions = True
            self.model.config.use_cache = False
            if hasattr(self.model.config, 'text_config'):
                self.model.config.text_config.output_attentions = True
        self._enable_memory_efficient_vision_attention()

    def _enable_memory_efficient_vision_attention(self):
        """Use segmented SDPA inside the vision encoder while keeping language-model attention eager."""
        import types
        visual = getattr(self.model, 'visual', None)
        blocks = getattr(visual, 'blocks', None)
        if not blocks:
            return
        try:
            from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import apply_rotary_pos_emb_vision
        except Exception:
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
                    outs.append(
                        F.scaled_dot_product_attention(
                            q[:, :, s0:s1, :], k[:, :, s0:s1, :], v[:, :, s0:s1, :],
                            attn_mask=None, dropout_p=0.0,
                        )
                    )
            attn_output = torch.cat(outs, dim=2).squeeze(0).transpose(0, 1).reshape(seq_length, -1)
            return attn_self.proj(attn_output)

        for blk in blocks:
            attn_mod = getattr(blk, 'attn', None)
            if attn_mod is not None and hasattr(attn_mod, 'qkv') and hasattr(attn_mod, 'proj'):
                attn_mod.forward = types.MethodType(_sdpa_vision_attn_forward, attn_mod)

        try:
            from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import apply_multimodal_rotary_pos_emb, repeat_kv
            lm = getattr(getattr(self.model, 'model', None), 'language_model', getattr(self.model, 'model', None))
            layers = getattr(lm, 'layers', None)
            if layers:
                L = len(layers)
                l0, l1 = max(1, int(L * 0.25)), max(2, int(L * 0.82))
                def _make_lm_attn(keep_attn):
                    def _lm_attn_fwd(self_a, hidden_states, attention_mask=None, position_ids=None, past_key_value=None, output_attentions=False, use_cache=False, cache_position=None, position_embeddings=None):
                        bsz, q_len, _ = hidden_states.size()
                        q = self_a.q_proj(hidden_states).view(bsz, q_len, -1, self_a.head_dim).transpose(1, 2)
                        k = self_a.k_proj(hidden_states).view(bsz, q_len, -1, self_a.head_dim).transpose(1, 2)
                        v = self_a.v_proj(hidden_states).view(bsz, q_len, -1, self_a.head_dim).transpose(1, 2)
                        cos, sin = position_embeddings
                        q, k = apply_multimodal_rotary_pos_emb(q, k, cos, sin, self_a.rope_scaling['mrope_section'])
                        k = repeat_kv(k, self_a.num_key_value_groups)
                        v = repeat_kv(v, self_a.num_key_value_groups)
                        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=True)
                        attn_out = self_a.o_proj(attn_out.transpose(1, 2).contiguous().reshape(bsz, q_len, -1))
                        if not (output_attentions and keep_attn):
                            return attn_out, None, past_key_value
                        tail = min(q_len, 96)
                        scores = torch.matmul(q[:, :, -tail:, :], k.transpose(2, 3)) / (self_a.head_dim ** 0.5)
                        iq = torch.arange(q_len - tail, q_len, device=scores.device).unsqueeze(1)
                        ik = torch.arange(0, q_len, device=scores.device).unsqueeze(0)
                        scores = scores.masked_fill((ik > iq).unsqueeze(0).unsqueeze(0), float('-inf'))
                        probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
                        full_p = torch.zeros((bsz, q.size(1), tail, q_len), dtype=probs.dtype, device=probs.device)
                        full_p.copy_(probs)
                        return attn_out, full_p, past_key_value
                    return _lm_attn_fwd
                for idx, lyr in enumerate(layers):
                    sa = getattr(lyr, 'self_attn', None)
                    if sa is not None:
                        sa.forward = types.MethodType(_make_lm_attn(l0 <= idx < l1), sa)
        except Exception:
            pass

    def input_generate(self, image, question, system_prompt=''):
        from qwen_vl_utils import process_vision_info
        if not isinstance(image, list):
            image = [image]
        sys_prompt = 'You are a GUI-grounding assistant. Given a GUI screenshot, identify the position of the UI element corresponding to the user command. Focus on the command-specific visible text, icon semantics, and spatial relations.'
        if system_prompt:
            sys_prompt = system_prompt
        messages = [{'role': 'system', 'content': sys_prompt}, {'role': 'user', 'content': [{'type': 'image', 'image': img} for img in image] + [{'type': 'text', 'text': question}]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(text=[text], images=image_inputs, videos=video_inputs, padding=True, return_tensors='pt')
        if hasattr(self.model, 'device'):
            inputs = inputs.to(self.model.device)
        elif hasattr(self.model, 'hf_device_map') or hasattr(self.model, 'device_map'):
            try:
                first_param_device = next(self.model.parameters()).device
                inputs = inputs.to(first_param_device)
            except StopIteration:
                inputs = inputs.to('cuda:0' if torch.cuda.is_available() else 'cpu')
        else:
            try:
                first_param_device = next(self.model.parameters()).device
                inputs = inputs.to(first_param_device)
            except (StopIteration, AttributeError):
                inputs = inputs.to('cuda:0' if torch.cuda.is_available() else 'cpu')
        return inputs

    def _bbox_attention_support(self, bbox, image_size):
        att = getattr(self, 'attention_heatmap', None)
        if att is None or image_size is None or not bbox or len(bbox) != 4:
            return 0.0
        att_np = _to_np(att).astype(np.float32)
        if att_np.ndim != 2 or att_np.size == 0:
            return 0.0
        if att_np.max() > att_np.min() + 1e-8:
            att_np = (att_np - att_np.min()) / (att_np.max() - att_np.min() + 1e-8)
        else:
            return 0.0
        H_g, W_g = att_np.shape
        W_img, H_img = max(1, int(image_size[0])), max(1, int(image_size[1]))
        gx1 = max(0, min(W_g - 1, int(np.floor(float(bbox[0]) * W_g / W_img)) - 1))
        gy1 = max(0, min(H_g - 1, int(np.floor(float(bbox[1]) * H_g / H_img)) - 1))
        gx2 = max(gx1 + 1, min(W_g, int(np.ceil(float(bbox[2]) * W_g / W_img)) + 1))
        gy2 = max(gy1 + 1, min(H_g, int(np.ceil(float(bbox[3]) * H_g / H_img)) + 1))
        patch = att_np[gy1:gy2, gx1:gx2]
        return float(patch.max()) if patch.size > 0 else 0.0

    def _model_scale(self):
        cfg = getattr(self.model, 'config', None)
        name_or_path = str(getattr(cfg, '_name_or_path', getattr(cfg, 'name_or_path', ''))).lower()
        if '7b' in name_or_path:
            return '7b'
        hidden_sz = getattr(cfg, 'hidden_size', None) or getattr(getattr(cfg, 'text_config', None), 'hidden_size', 2048)
        return '7b' if int(hidden_sz or 2048) > 2560 else '3b'

    def prior_judgement(self, question, ocr_result, caption_result, image_size=None):
        """Evaluate high-confidence OCR/Caption priors with margin and attention support."""
        self.prior_result = {'result': False}
        sim_thresh_ocr = 0.78
        sim_thresh_cap = 0.78
        ocr_conf_min = 0.55
        cap_conf_min = 0.20
        candidates = []
        ocr_sims = []
        if isinstance(ocr_result, (list, tuple)):
            for it in ocr_result:
                try:
                    txt_val = str(it.get('text', '')).strip()
                    if not any(ch.isalnum() for ch in txt_val):
                        continue
                    sim = float(it.get('similarity_score', 0.0))
                    conf = float(it.get('confidence', 0.0))
                    if conf < ocr_conf_min:
                        continue
                    ocr_sims.append(sim)
                    att_sup = self._bbox_attention_support(it.get('bbox'), image_size)
                    weighted = sim + 0.12 * att_sup
                    candidates.append(('ocr', it, weighted, sim, att_sup))
                except Exception:
                    continue
        cap_sims = []
        if isinstance(caption_result, (list, tuple)):
            for it in caption_result:
                try:
                    sim = float(it.get('similarity_score', 0.0))
                    conf = float(it.get('confidence', 0.0))
                    if conf < cap_conf_min:
                        continue
                    cap_sims.append(sim)
                    att_sup = self._bbox_attention_support(it.get('bbox'), image_size)
                    weighted = sim + 0.15 * att_sup
                    candidates.append(('caption', it, weighted, sim, att_sup))
                except Exception:
                    continue
        if not candidates:
            return False
        candidates.sort(key=lambda x: x[2], reverse=True)
        source, item, weighted, sim, att_sup = candidates[0]
        bbox = item.get('bbox', None)
        if not bbox or len(bbox) != 4:
            return False
        same_mod_sims = sorted(ocr_sims if source == 'ocr' else cap_sims, reverse=True)
        margin = (same_mod_sims[0] - same_mod_sims[1]) if len(same_mod_sims) >= 2 else 1.0
        thresh = sim_thresh_cap if source == 'caption' else sim_thresh_ocr
        is_reliable = (sim >= thresh) and (margin >= 0.08 or att_sup >= 0.35)
        self.prior_result = {
            'result': bool(is_reliable),
            'source': source,
            'bbox': [int(b) for b in bbox],
            'point': ((int(bbox[0]) + int(bbox[2])) // 2, (int(bbox[1]) + int(bbox[3])) // 2),
            'text': item.get('caption', '') if source == 'caption' else item.get('text', ''),
            'score': float(sim),
            'margin': float(margin),
            'att_support': float(att_sup),
            'resize': 1.0,
        }
        return bool(is_reliable)

    @torch.no_grad()
    def ground(self, image, question, g_bbox=None, fusion='cs', use_prior=False, use_token_filter=True, token_tau_v=0.5, use_layer_filter=False, use_head_filter=True, localization='two_stage', **fusion_kwargs):
        """
        Trifuse pipeline.
        1. Extract an attention heatmap with query-token and attention-head filtering.
        2. Extract OCR and icon-caption heatmaps on the same patch grid.
        3. Fuse the three modality heatmaps with CS fusion by default.
        4. Refine the fused-map prediction with two-stage crop-and-zoom localization.
        """
        if isinstance(image, str):
            image_size = Image.open(image).size
        elif isinstance(image, Image.Image):
            image_size = image.size
        else:
            raise ValueError('image must be a file path or PIL.Image')
        fused_heatmap, modal_weights, _ = self._run_fusion_stage(
            image=image,
            question=question,
            fusion=fusion,
            use_token_filter=use_token_filter,
            token_tau_v=token_tau_v,
            use_layer_filter=use_layer_filter,
            use_head_filter=use_head_filter,
            fusion_kwargs=fusion_kwargs,
        )
        if use_prior:
            self.prior_judgement(question, self.ocr_scored_result, self.caption_scored_result)
            if self.prior_result.get('result'):
                return self.prior_result
        if localization not in {'two_stage', 'heatmap', 'direct'}:
            raise ValueError('localization must be one of: two_stage, heatmap, direct')
        if localization == 'two_stage':
            result = self.two_stage_localize(
                image=image,
                question=question,
                coarse_heatmap=fused_heatmap,
                image_size=image_size,
                fusion=fusion,
                use_token_filter=use_token_filter,
                token_tau_v=token_tau_v,
                use_layer_filter=use_layer_filter,
                use_head_filter=use_head_filter,
                fusion_kwargs=fusion_kwargs,
            )
        else:
            result = self.localize_from_heatmap(fused_heatmap, image_size=image_size, mode=localization)
        result['modal_weights'] = np.asarray(modal_weights).tolist()
        result['fusion'] = fusion
        result['localization'] = localization
        return result

    def forward(self, image, question, **kwargs):
        return self.ground(image, question, **kwargs)

    def _cap_stage_image(self, image):
        pil_img = Image.open(image).convert('RGB') if isinstance(image, str) else image.convert('RGB')
        max_px = int(os.environ.get('TRIFUSE_MAX_PIXELS', '2073600') or 0)
        w, h = pil_img.size
        if max_px > 0 and (w * h > max_px):
            sc = float((max_px / float(w * h)) ** 0.5)
            nw = max(64, int(round(w * sc)))
            nh = max(64, int(round(h * sc)))
            return pil_img.resize((nw, nh), Image.Resampling.LANCZOS)
        return pil_img

    def _run_fusion_stage(self, image, question, fusion='cs', use_token_filter=True, token_tau_v=0.5, use_layer_filter=False, use_head_filter=True, fusion_kwargs=None):
        fusion_kwargs = fusion_kwargs or {}
        orig_sz = Image.open(image).size if isinstance(image, str) else (image.size if isinstance(image, Image.Image) else None)
        image = self._cap_stage_image(image)
        inputs = self.input_generate(image, question)
        att_fused, attn_fused_shape = self.extract_attention_heatmap(
            inputs=inputs,
            image=image,
            question=question,
            use_token_filter=use_token_filter,
            token_tau_v=token_tau_v,
            use_layer_filter=use_layer_filter,
            use_head_filter=use_head_filter,
        )
        att_fused = stabilize_gui_heatmap(att_fused)
        if fusion in {'attention', 'att'}:
            self.ocr_heatmap = np.zeros(attn_fused_shape, dtype=np.float32)
            self.caption_heatmap = np.zeros(attn_fused_shape, dtype=np.float32)
            self.ocr_scored_result = []
            self.caption_scored_result = []
            self.ocr_meta = None
            self.caption_meta = None
            self.prior_result = {'result': False}
            att_np = _to_np(att_fused).astype(np.float32)
            att_np = np.nan_to_num(att_np, nan=0.0, posinf=0.0, neginf=0.0)
            if att_np.max() > att_np.min() + 1e-8:
                att_np = (att_np - att_np.min()) / (att_np.max() - att_np.min() + 1e-8)
            else:
                att_np = np.zeros_like(att_np, dtype=np.float32)
            self.attention_heatmap = att_fused
            self.fused_heatmap = att_np
            self.modal_weights = np.array([1.0, 0.0, 0.0], dtype=np.float32)
            return att_np, self.modal_weights, attn_fused_shape
        is_stage2 = bool(fusion_kwargs.get('_is_stage2', False))
        carried_cap = fusion_kwargs.get('_carried_cap_items', None)
        carried_ocr = fusion_kwargs.get('_carried_ocr_items', None)
        self.get_ocr_caption(
            image,
            question,
            attn_fused_shape,
            self.filtered_query_tokens,
            orig_size=orig_sz,
            enable_rerank=(not is_stage2),
            carried_items=carried_cap,
            carried_ocr_items=carried_ocr,
            is_stage2=is_stage2,
        )
        cs_kwargs = {k: v for k, v in fusion_kwargs.items() if not str(k).startswith('_')}
        if fusion == 'cs':
            fused_heatmap, modal_weights = self.fuse_modal_heatmap_consensus(
                att_fused,
                self.ocr_heatmap,
                self.caption_heatmap,
                **cs_kwargs,
            )
        elif fusion == 'average':
            fused_heatmap, modal_weights = self.fuse_modal_heatmap_average(
                att_fused,
                self.ocr_heatmap,
                self.caption_heatmap,
            )
        elif fusion == 'custom':
            fused_heatmap, modal_weights = self.fuse_modal_heatmap_custom(
                att_fused,
                self.ocr_heatmap,
                self.caption_heatmap,
            )
        elif fusion == 'ocr':
            hm = _to_np(self.ocr_heatmap).astype(np.float32)
            fused_heatmap = (hm - hm.min()) / (hm.max() - hm.min() + 1e-8) if hm.max() > hm.min() + 1e-8 else np.zeros_like(hm)
            modal_weights = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        elif fusion == 'caption':
            hm = _to_np(self.caption_heatmap).astype(np.float32)
            fused_heatmap = (hm - hm.min()) / (hm.max() - hm.min() + 1e-8) if hm.max() > hm.min() + 1e-8 else np.zeros_like(hm)
            modal_weights = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        else:
            raise ValueError('fusion must be one of: cs, average, custom, attention, ocr, caption')
        self.attention_heatmap = att_fused
        self.fused_heatmap = fused_heatmap
        self.modal_weights = modal_weights
        stage_sz = image.size if isinstance(image, Image.Image) else orig_sz
        if orig_sz is not None and stage_sz is not None and stage_sz != orig_sz:
            sx_st = float(orig_sz[0]) / float(max(1, stage_sz[0]))
            sy_st = float(orig_sz[1]) / float(max(1, stage_sz[1]))
            for items in (self.ocr_scored_result, self.caption_scored_result):
                if isinstance(items, (list, tuple)):
                    for it in items:
                        b = it.get('bbox')
                        if b and len(b) == 4:
                            it['bbox'] = [int(round(b[0] * sx_st)), int(round(b[1] * sy_st)), int(round(b[2] * sx_st)), int(round(b[3] * sy_st))]
        self.prior_judgement(question, self.ocr_scored_result, self.caption_scored_result, image_size=orig_sz)
        return fused_heatmap, modal_weights, attn_fused_shape

    def filter_layers_by_quality(self, layer_maps, topk_layers=None, use_filter=True):
        """Internal helper."""
        if not layer_maps:
            return (torch.tensor([], dtype=torch.long), torch.tensor([]))
        maps = torch.stack(layer_maps, 0)
        if not use_filter:
            return (torch.arange(maps.size(0), device=maps.device), maps)
        flat = maps.view(maps.size(0), -1)
        p = flat / (flat.sum(-1, keepdim=True) + 1e-06)
        ent = -(p * p.clamp_min(1e-09).log()).sum(-1)
        topk_mass = p.topk(max(4, p.size(-1) // 100), dim=-1).values.sum(-1)
        sharp = topk_mass / (ent + 1e-06)
        if topk_layers is None:
            topk_layers = max(4, maps.size(0) // 2)
        k = min(topk_layers, maps.size(0))
        keep_indices = torch.topk(sharp, k=k).indices
        return (keep_indices, maps[keep_indices])

    def _head_spatial_entropy(self, vector, H, W):
        from scipy.ndimage import label as _nd_label

        if isinstance(vector, np.ndarray):
            raw_hm = vector.reshape(H, W).astype(np.float32, copy=False)
        else:
            raw_hm = _to_np(vector.view(H, W)).astype(np.float32)
        if not np.isfinite(raw_hm).all():
            return float('inf')
        heatmap = raw_hm
        heatmap = np.maximum(heatmap, 0.0)
        total_sum = float(heatmap.sum())
        if total_sum < 0.12 or float(heatmap.max()) < 0.012:
            return float('inf')

        # Reject attention-sink heads that dump mass onto the first/last vision
        # patch or extreme border corners.
        flat = heatmap.ravel()
        peak_idx = int(np.argmax(flat))
        peak_y, peak_x = divmod(peak_idx, W)
        peak_ratio = float(flat[peak_idx]) / (total_sum + 1e-8)
        is_corner_sink = (
            peak_idx in (0, 1, flat.size - 1)
            or ((peak_y in (0, H - 1)) and (peak_x in (0, W - 1)))
        )
        if is_corner_sink and peak_ratio > 0.35:
            return float('inf')

        # Paper-aligned spatial entropy: threshold the attention map into
        # 8-connected regions, then compute entropy from each region's attention
        # mass rather than its pixel area.
        mean_val = float(heatmap.mean())
        std_val = float(heatmap.std())
        mask = heatmap > (mean_val + 0.5 * std_val)
        active_pixels = int(mask.sum())
        if active_pixels == 0:
            mask = heatmap > mean_val
            active_pixels = int(mask.sum())
        if active_pixels == 0 or active_pixels > int(0.6 * H * W):
            return float('inf')

        labeled, num_features = _nd_label(mask, structure=np.ones((3, 3), dtype=np.uint8))
        if num_features == 0:
            return float('inf')
        masses = np.bincount(labeled.ravel(), weights=heatmap.ravel())[1:].astype(np.float32)
        areas = np.bincount(labeled.ravel())[1:].astype(np.int32)
        valid = masses > 0.0
        masses = masses[valid]
        areas = areas[valid]
        if masses.size == 0:
            return float('inf')

        probs = masses / (masses.sum() + 1e-8)
        region_entropy = float(-(probs * np.log(probs + 1e-9)).sum())

        # A single 1-pixel spike has region_entropy == 0.0 by definition; add a
        # mild pixel-level dispersion term and single-pixel sink penalty so genuine
        # multi-patch semantic heads beat degenerate 1-patch spikes.
        active_vals = heatmap[mask]
        p_pix = active_vals / (active_vals.sum() + 1e-8)
        pixel_entropy = float(-(p_pix * np.log(p_pix + 1e-9)).sum()) / max(1.0, float(np.log(H * W + 1.0)))
        dominant_idx = int(np.argmax(masses))
        sink_penalty = 2.5 if (int(areas[dominant_idx]) <= 1 and peak_ratio > 0.5) else 0.0
        raw_ent = region_entropy + 0.15 * pixel_entropy + sink_penalty
        return float((raw_ent + 0.05) / (min(1.0, total_sum) ** 0.35))

    @torch.no_grad()
    def extract_attention_heatmap(self, inputs, image, question, use_token_filter=True, token_topk=3, token_tau_v=0.5, use_layer_filter=False, layer_topk=8, layer_filter='quality', band_ratio=(1 / 3, 35 / 36), use_head_filter=True, head_topk=6):
        """Build the attention modality from filtered query tokens and spatially concentrated heads."""
        outputs = self.model(
            **inputs,
            output_attentions=True,
            output_hidden_states=True,
            return_dict=True,
            use_cache=False,
        )
        pos, pos_end = self._get_image_token_span(inputs)
        H, W = self._infer_patch_grid(inputs, pos_end - pos)
        query_indices, query_weights = self._select_query_tokens(
            inputs=inputs,
            outputs=outputs,
            image=image,
            question=question,
            mode='auto' if use_token_filter else 'last',
            topk=token_topk if use_token_filter else 1,
            tau_v=token_tau_v,
        )
        self.filtered_query_tokens = self._decode_query_tokens(inputs, query_indices)
        self.filtered_query_weights = list(query_weights)
        all_attentions = outputs.attentions
        L = len(all_attentions)
        if use_layer_filter and layer_filter == 'band_ratio':
            l0 = int(L * band_ratio[0])
            l1 = int(L * band_ratio[1])
        elif L >= 12:
            # Focus on the middle-to-late visual-semantic grounding layers
            l0 = max(1, int(L * 0.25))
            l1 = max(l0 + 1, int(L * 0.82))
        else:
            l0 = 0
            l1 = L
        if use_head_filter and not use_layer_filter:
            token_maps = []
            for query_idx, token_weight in zip(query_indices, query_weights):
                head_candidates = []
                for layer_idx in range(l0, l1):
                    A = all_attentions[layer_idx]
                    if isinstance(A, (list, tuple)):
                        A = A[0]
                    if A.dim() == 4:
                        A = A[0]
                    q_row = (query_idx - A.size(-1) + A.size(-2)) if A.size(-2) < A.size(-1) else query_idx
                    heads = torch.nan_to_num(A[:, q_row, pos:pos_end].float(), nan=0.0, posinf=0.0, neginf=0.0)
                    heads_np = _to_np(heads.view(heads.size(0), H, W)).astype(np.float32)
                    for head_idx in range(heads.size(0)):
                        vec = heads[head_idx]
                        entropy = self._head_spatial_entropy(heads_np[head_idx], H, W)
                        head_candidates.append((entropy, vec))
                if not head_candidates:
                    continue
                finite_scores = [s for s, _ in head_candidates if np.isfinite(s)]
                fallback_score = max(finite_scores) + 1.0 if finite_scores else 1.0
                head_candidates = [
                    (s if np.isfinite(s) else fallback_score, vec)
                    for s, vec in head_candidates
                ]
                head_candidates.sort(key=lambda item: item[0])
                selected_heads = head_candidates[:min(max(1, int(head_topk)), len(head_candidates))]
                ent = torch.tensor([s for s, _ in selected_heads], dtype=torch.float32, device=selected_heads[0][1].device)
                weights = torch.softmax(-ent, dim=0)
                token_map = torch.stack([vec * w for w, (_, vec) in zip(weights, selected_heads)], 0).sum(0)
                token_maps.append(token_map * float(token_weight))
            if not token_maps:
                raise ValueError('No valid attention maps extracted from global top-k heads')
            fused = torch.stack(token_maps, 0).sum(0).view(H, W)
            fused = (fused - fused.min()) / (fused.max() - fused.min() + 1e-6)
            del outputs
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return fused, (H, W)
        layer_maps = []
        for layer_idx in range(l0, l1):
            A = all_attentions[layer_idx]
            if isinstance(A, (list, tuple)):
                A = A[0]
            if A.dim() == 4:
                A = A[0]
            token_maps = []
            for query_idx, token_weight in zip(query_indices, query_weights):
                q_row = (query_idx - A.size(-1) + A.size(-2)) if A.size(-2) < A.size(-1) else query_idx
                heads = torch.nan_to_num(A[:, q_row, pos:pos_end].float(), nan=0.0, posinf=0.0, neginf=0.0)
                head_maps = []
                head_scores = []
                for head_idx in range(heads.size(0)):
                    vec = heads[head_idx]
                    entropy = self._head_spatial_entropy(vec, H, W)
                    head_scores.append(entropy)
                if not np.isfinite(head_scores).any():
                    head_scores = [1.0 for _ in head_scores]
                else:
                    finite_max = max(s for s in head_scores if np.isfinite(s))
                    head_scores = [s if np.isfinite(s) else finite_max + 1.0 for s in head_scores]
                if use_head_filter:
                    k = min(max(1, int(head_topk)), heads.size(0))
                    keep = torch.tensor(np.argsort(head_scores)[:k], device=heads.device, dtype=torch.long)
                else:
                    keep = torch.arange(heads.size(0), device=heads.device)
                ent = torch.tensor([head_scores[int(i.item())] for i in keep], dtype=torch.float32, device=heads.device)
                weights = torch.softmax(-ent, dim=0)
                for w_h, head_idx in zip(weights, keep):
                    head_maps.append(heads[head_idx] * w_h)
                token_map = torch.stack(head_maps, 0).sum(0) * float(token_weight)
                token_maps.append(token_map)
            layer_map = torch.stack(token_maps, 0).sum(0).view(H, W)
            layer_map = (layer_map - layer_map.min()) / (layer_map.max() - layer_map.min() + 1e-6)
            layer_maps.append(layer_map)
        if use_layer_filter:
            if layer_filter == 'quality':
                _, selected_maps = self.filter_layers_by_quality(layer_maps, topk_layers=layer_topk, use_filter=True)
                fused = selected_maps.mean(0)
            else:
                fused = torch.stack(layer_maps, 0).mean(0)
        else:
            fused = torch.stack(layer_maps, 0).mean(0)
        fused = (fused - fused.min()) / (fused.max() - fused.min() + 1e-6)
        del outputs
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return fused, (H, W)

    def _get_image_token_span(self, inputs):
        """Internal helper."""
        vs = self.processor.tokenizer.convert_tokens_to_ids('<|vision_start|>')
        ve = self.processor.tokenizer.convert_tokens_to_ids('<|vision_end|>')
        ids = inputs['input_ids'][0].tolist()
        pos = ids.index(vs) + 1
        pos_end = ids.index(ve)
        return (pos, pos_end)

    def _get_question_end_position(self, inputs, image, question):
        """Internal helper."""
        from qwen_vl_utils import process_vision_info
        if not isinstance(image, list):
            image = [image]
        sys_prompt = 'You are a GUI-grounding assistant. Given a GUI screenshot, identify the position of the UI element corresponding to the user command. Focus on the command-specific visible text, icon semantics, and spatial relations.'
        messages = [{'role': 'system', 'content': sys_prompt}, {'role': 'user', 'content': [{'type': 'image', 'image': img} for img in image] + [{'type': 'text', 'text': question}]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        image_inputs, video_inputs = process_vision_info(messages)
        question_inputs = self.processor(text=[text], images=image_inputs, videos=video_inputs, padding=True, return_tensors='pt')
        if hasattr(self.model, 'device'):
            question_inputs = question_inputs.to(self.model.device)
        elif hasattr(self.model, 'hf_device_map') or hasattr(self.model, 'device_map'):
            try:
                first_param_device = next(self.model.parameters()).device
                question_inputs = question_inputs.to(first_param_device)
            except StopIteration:
                question_inputs = question_inputs.to('cuda:0' if torch.cuda.is_available() else 'cpu')
        else:
            try:
                first_param_device = next(self.model.parameters()).device
                question_inputs = question_inputs.to(first_param_device)
            except (StopIteration, AttributeError):
                question_inputs = question_inputs.to('cuda:0' if torch.cuda.is_available() else 'cpu')
        question_ids = question_inputs['input_ids'][0]
        question_end_pos = question_ids.shape[0] - 1
        return question_end_pos

    def _decode_query_tokens(self, inputs, query_indices):
        token_texts = []
        token_ids = inputs['input_ids'][0]
        for idx in query_indices:
            tok = self.processor.tokenizer.decode([int(token_ids[int(idx)])], skip_special_tokens=True)
            tok = tok.replace('Ġ', '').strip()
            if tok:
                token_texts.append(tok)
        return token_texts

    def _question_token_span(self, token_ids, question, search_start):
        """Find the token span of the raw user command inside the chat-template ids."""
        try:
            q_ids = self.processor.tokenizer(question, add_special_tokens=False).input_ids
        except Exception:
            q_ids = []
        if not q_ids:
            return None
        ids = [int(x) for x in token_ids]
        q_ids = [int(x) for x in q_ids]
        best = None
        max_start = len(ids) - len(q_ids)
        for start in range(max(0, int(search_start)), max_start + 1):
            if ids[start:start + len(q_ids)] == q_ids:
                best = (start, start + len(q_ids))
        return best

    def _infer_patch_grid(self, inputs, img_tok_len):
        """Internal helper."""
        if 'image_grid_thw' in inputs and inputs['image_grid_thw'] is not None:
            thw = inputs['image_grid_thw'][0]
            Hc, Wc = (int(thw[-2]), int(thw[-1]))
            if Hc * Wc / 4 == img_tok_len:
                return (Hc // 2, Wc // 2)
            else:
                return (Hc, Wc)
        Wpix = inputs['pixel_values'].shape[-1]
        Hpix = inputs['pixel_values'].shape[-2]
        Hn, Wn = _nearest_hw_from_tokens(img_tok_len, target_ratio=Wpix / max(Hpix, 1))
        return (Hn, Wn)

    def fuse_modal_heatmap_average(self, att_heatmap, ocr_heatmap, caption_heatmap):
        """Internal helper."""
        att_heatmap = _to_np(att_heatmap)
        ocr_heatmap = _to_np(ocr_heatmap)
        caption_heatmap = _to_np(caption_heatmap)
        att_heatmap_norm = (att_heatmap - att_heatmap.min()) / (att_heatmap.max() - att_heatmap.min() + 1e-08)
        ocr_heatmap_norm = (ocr_heatmap - ocr_heatmap.min()) / (ocr_heatmap.max() - ocr_heatmap.min() + 1e-08)
        caption_heatmap_norm = (caption_heatmap - caption_heatmap.min()) / (caption_heatmap.max() - caption_heatmap.min() + 1e-08)
        modal_weights = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0])
        fused_heatmap = modal_weights[0] * att_heatmap_norm + modal_weights[1] * ocr_heatmap_norm + modal_weights[2] * caption_heatmap_norm
        fused_heatmap = (fused_heatmap - fused_heatmap.min()) / (fused_heatmap.max() - fused_heatmap.min() + 1e-08)
        return (fused_heatmap, modal_weights)

    def fuse_modal_heatmap_custom(self, att_heatmap, ocr_heatmap, caption_heatmap, weights=(0.6, 0.2, 0.2)):
        """Fixed-weight linear fusion baseline (0.6 Attention + 0.2 OCR + 0.2 Caption)."""
        att_heatmap = _to_np(att_heatmap)
        ocr_heatmap = _to_np(ocr_heatmap)
        caption_heatmap = _to_np(caption_heatmap)
        att_norm = (att_heatmap - att_heatmap.min()) / (att_heatmap.max() - att_heatmap.min() + 1e-08)
        ocr_norm = (ocr_heatmap - ocr_heatmap.min()) / (ocr_heatmap.max() - ocr_heatmap.min() + 1e-08)
        cap_norm = (caption_heatmap - caption_heatmap.min()) / (caption_heatmap.max() - caption_heatmap.min() + 1e-08)
        modal_weights = np.asarray(weights, dtype=np.float32)
        modal_weights = modal_weights / (modal_weights.sum() + 1e-08)
        fused_heatmap = modal_weights[0] * att_norm + modal_weights[1] * ocr_norm + modal_weights[2] * cap_norm
        fused_heatmap = (fused_heatmap - fused_heatmap.min()) / (fused_heatmap.max() - fused_heatmap.min() + 1e-08)
        return (fused_heatmap, modal_weights)

    def _modality_reliability(self, hm_norm, scored_items, default_rel=0.5):
        if float(hm_norm.max()) <= 1e-6:
            return 0.0
        best_sim = 0.0
        if isinstance(scored_items, (list, tuple)) and scored_items:
            for item in scored_items:
                try:
                    if 'text' in item and not any(ch.isalnum() for ch in str(item.get('text', ''))):
                        continue
                    s = float(item.get('similarity_score', item.get('relevance_score', 0.0)))
                    if s > best_sim:
                        best_sim = s
                except Exception:
                    continue
        else:
            best_sim = float(default_rel)
        if best_sim < 0.50:
            return 0.0
        calibrated = (best_sim - 0.48) / (0.88 - 0.48)
        active_ratio = float((hm_norm > 0.2).mean())
        sparsity_bonus = 1.0 if active_ratio < 0.25 else max(0.25, 1.0 - (active_ratio - 0.25))
        return float(np.clip(calibrated * sparsity_bonus, 0.0, 1.0))

    def fuse_modal_heatmap_consensus(self, att_heatmap, ocr_heatmap, caption_heatmap, consensus_mode='product', q_attn=0.8, q_ocr=0.8, q_cap=0.8, tau_min=0.35, peak_threshold=0.8, alpha=10.0, beta=2.0, lambda_enhance=0.5, single_peak_conf_min=0.2, single_peak_support_min=0.08, eps=1e-06):
        """Fuse modality heatmaps with the paper's Consensus-SinglePeak rule."""
        from scipy.ndimage import gaussian_filter, maximum_filter

        def _normalize_map(hm):
            hm_np = _to_np(hm).astype(np.float32)
            hm_np = np.nan_to_num(hm_np, nan=0.0, posinf=0.0, neginf=0.0)
            hm_max = float(hm_np.max())
            hm_min = float(hm_np.min())
            if hm_max > hm_min + 1e-8:
                hm_np = (hm_np - hm_min) / (hm_max - hm_min + 1e-08)
            else:
                hm_np = np.zeros_like(hm_np, dtype=np.float32)
            return hm_np

        A = _normalize_map(att_heatmap)
        O = _normalize_map(ocr_heatmap)
        C = _normalize_map(caption_heatmap)
        H, W = A.shape
        window_size = max(3, min(H, W) // 16)
        if window_size % 2 == 0:
            window_size += 1

        rel_att = 0.65 if float(A.max()) > 1e-6 else 0.0
        ocr_items = getattr(self, 'ocr_scored_result', None) or []
        cap_items = getattr(self, 'caption_scored_result', None) or []
        ocr_top_sim = max((float(x.get('similarity_score', 0.0)) for x in ocr_items), default=0.0)
        cap_top_sim = max((float(x.get('similarity_score', 0.0)) for x in cap_items), default=0.0)
        rel_ocr = self._modality_reliability(O, ocr_items, default_rel=0.45)
        rel_cap = self._modality_reliability(C, cap_items, default_rel=0.45)
        if cap_top_sim >= 0.95:
            rel_ocr = 0.0
            rel_cap = 1.0
        elif ocr_top_sim >= 0.65 and cap_top_sim < 0.65 and (ocr_top_sim - cap_top_sim) >= 0.06:
            rel_cap = 0.0 if cap_top_sim < 0.58 else (rel_cap * 0.30)
        elif cap_top_sim >= 0.85 and (cap_top_sim - ocr_top_sim) >= 0.04:
            rel_ocr = 0.0 if ocr_top_sim < 0.90 else (rel_ocr * 0.15)

        O_eff = O * (0.35 + 0.65 * rel_ocr) if rel_ocr > 0.0 else np.zeros_like(O)
        C_eff = C * (0.35 + 0.65 * rel_cap) if rel_cap > 0.0 else np.zeros_like(C)

        # Pairwise + tri-modal consensus so pure-text (A+O) and pure-icon (A+C)
        # targets still produce strong consensus energy when the third modality is 0.
        pair_cons = A * O_eff + A * C_eff
        tri_cons = A * O_eff * C_eff
        if consensus_mode == 'product':
            M_cons = tri_cons + 0.75 * pair_cons if float(tri_cons.max()) > 1e-5 else pair_cons
        elif consensus_mode == 'pairwise':
            M_cons = pair_cons
        else:
            stacked = np.stack([A, O_eff, C_eff], axis=0)
            sorted_stack = np.sort(stacked, axis=0)
            M_cons = 0.5 * (sorted_stack[1, :, :] + sorted_stack[2, :, :])
        raw_cons_max = float(M_cons.max())
        M_cons = _normalize_map(M_cons)
        if max(rel_ocr, rel_cap) >= 0.90 and raw_cons_max < 0.25:
            M_cons = M_cons * (raw_cons_max / 0.25)

        def _detect_peaks_ratio(heatmap, threshold_ratio):
            max_val = float(heatmap.max())
            if max_val <= 1e-6:
                return np.zeros_like(heatmap, dtype=np.float32)
            threshold = max(max_val * threshold_ratio, float(tau_min))
            local_max = maximum_filter(heatmap, size=window_size)
            peaks_mask = (heatmap >= local_max - 1e-6) & (heatmap >= threshold)
            return peaks_mask.astype(np.float32)

        def _detect_peaks_quantile(heatmap, q):
            if float(heatmap.max()) <= 1e-6:
                return np.zeros_like(heatmap, dtype=np.float32)
            t_raw = float(np.quantile(heatmap.astype(np.float64).ravel(), q))
            threshold = max(t_raw, float(tau_min))
            local_max = maximum_filter(heatmap, size=window_size)
            peaks_mask = (heatmap >= local_max - 1e-6) & (heatmap >= threshold)
            return peaks_mask.astype(np.float32)

        if peak_threshold is not None:
            pt = float(peak_threshold)
            P_A = _detect_peaks_ratio(A, pt)
            P_O = _detect_peaks_ratio(O_eff, pt)
            P_C = _detect_peaks_ratio(C_eff, pt)
        else:
            P_A = _detect_peaks_quantile(A, float(q_attn))
            P_O = _detect_peaks_quantile(O_eff, float(q_ocr))
            P_C = _detect_peaks_quantile(C_eff, float(q_cap))

        support_min = 0.0 if single_peak_support_min is None else float(single_peak_support_min)
        conf_min = 0.0 if single_peak_conf_min is None else float(single_peak_conf_min)
        A_sup = maximum_filter(A, size=3)
        O_sup = maximum_filter(O_eff, size=3)
        C_sup = maximum_filter(C_eff, size=3)

        M_single = np.zeros_like(M_cons, dtype=np.float32)
        modalities = [
            ('att', A, P_A, [O_sup, C_sup], rel_att),
            ('ocr', O_eff, P_O, [A_sup, C_sup], rel_ocr),
            ('caption', C_eff, P_C, [A_sup, O_sup], rel_cap),
        ]
        for mod_name, mod_map, mod_peaks, other_mods, mod_rel in modalities:
            if mod_rel <= 0.0:
                continue
            peak_positions = np.where(mod_peaks > 0.5)
            if len(peak_positions[0]) == 0:
                continue
            for y, x in zip(peak_positions[0], peak_positions[1]):
                v_s = float(mod_map[y, x])
                v_others = [float(other_mod[y, x]) for other_mod in other_mods]
                sum_others = sum(v_others)
                S_p = sum_others / (v_s + eps)
                # Keep high-confidence prior peaks (e.g. exact OCR/Caption match)
                # even when other modalities are weak, while suppressing unsupported noise.
                eff_sup_min = max(support_min, 0.35) if (max(rel_ocr, rel_cap) >= 0.90 and mod_rel < 0.75) else support_min
                if S_p < eff_sup_min and mod_rel < 0.72:
                    continue
                conf_p = 1.0 / (1.0 + np.exp(-(alpha * S_p - beta)))
                if conf_p < conf_min and mod_rel < 0.72:
                    continue
                gain_factor = 1.0 + lambda_enhance * (2.0 * conf_p - 1.0)
                M_single[y, x] += max(0.0, gain_factor) * v_s * (0.5 + 0.5 * mod_rel)

        if float(M_single.max()) > 1e-6:
            M_single = gaussian_filter(M_single, sigma=0.85)
            M_single = _normalize_map(M_single)

        w_raw = np.array([max(0.2, rel_att), max(0.05, rel_ocr), max(0.05, rel_cap)], dtype=np.float32)
        modal_weights = w_raw / (w_raw.sum() + 1e-8)
        M_base = _normalize_map(
            modal_weights[0] * A + modal_weights[1] * O_eff + modal_weights[2] * C_eff
        )

        if float(M_cons.max()) > 1e-6:
            fused = 0.45 * M_cons + 0.30 * M_single + 0.25 * M_base
        else:
            fused = 0.45 * M_single + 0.55 * M_base
        fused = _normalize_map(fused)
        return (fused, modal_weights)

    def localize_from_heatmap(self, heatmap, image_size, mode='heatmap', threshold=None, min_component_area=1):
        """
        Convert the fused heatmap into an image-space prediction.

        direct returns only the global peak point. heatmap thresholds the map,
        selects the connected component with the strongest peak/mass support, and
        returns its energy-weighted centroid and bounding box.
        """
        Hm = _to_np(heatmap).astype(np.float32)
        if Hm.ndim != 2:
            raise ValueError('heatmap must be a 2D array')
        Hm = np.nan_to_num(Hm, nan=0.0, posinf=0.0, neginf=0.0)
        if Hm.max() > Hm.min() + 1e-8:
            Hm = (Hm - Hm.min()) / (Hm.max() - Hm.min() + 1e-08)
        else:
            Hm = np.zeros_like(Hm, dtype=np.float32)
        H_grid, W_grid = Hm.shape
        peak_y, peak_x = np.unravel_index(np.argmax(Hm), Hm.shape)
        peak_point = (
            int(np.clip(round((peak_x + 0.5) * image_size[0] / max(W_grid, 1)), 0, image_size[0] - 1)),
            int(np.clip(round((peak_y + 0.5) * image_size[1] / max(H_grid, 1)), 0, image_size[1] - 1)),
        )
        if mode == 'direct':
            return {'result': True, 'source': 'fused_heatmap', 'point': peak_point, 'bbox': None, 'score': float(Hm[peak_y, peak_x])}
        tau = float(threshold) if threshold is not None else max(_otsu_threshold(Hm), float(np.quantile(Hm, 0.80)))
        mask = (Hm >= tau).astype(np.uint8)
        comps = [c for c in _connected_components(mask, Hm) if c['size'] >= int(min_component_area)]
        selected = None
        if comps:
            max_mass = max(float(c.get('mass', c['peak'])) for c in comps) + 1e-8
            def _comp_rank(comp):
                contains_peak = 1.0 if (comp['bbox'][0] <= peak_x < comp['bbox'][2] and comp['bbox'][1] <= peak_y < comp['bbox'][3]) else 0.0
                mass_norm = float(comp.get('mass', comp['peak'])) / max_mass
                return float(comp['peak']) * (0.65 + 0.25 * mass_norm + 0.10 * contains_peak)
            selected = max(comps, key=_comp_rank)
        if selected is None:
            x1 = max(0, peak_x - 1)
            y1 = max(0, peak_y - 1)
            x2 = min(W_grid, peak_x + 2)
            y2 = min(H_grid, peak_y + 2)
            bbox_hm = (x1, y1, x2, y2)
            score = float(Hm[peak_y, peak_x])
            point = peak_point
        else:
            bbox_hm = selected['bbox']
            score = float(selected['peak'])
            if 'center' in selected and selected['center'] is not None:
                cx_hm, cy_hm = selected['center']
            else:
                cx_hm = 0.5 * (bbox_hm[0] + bbox_hm[2] - 1)
                cy_hm = 0.5 * (bbox_hm[1] + bbox_hm[3] - 1)
            px_hm, py_hm = selected.get('peak_xy', (float(peak_x), float(peak_y)))
            blend_x = 0.65 * float(cx_hm) + 0.35 * float(px_hm)
            blend_y = 0.65 * float(cy_hm) + 0.35 * float(py_hm)
            point = (
                int(np.clip(round((blend_x + 0.5) * image_size[0] / max(W_grid, 1)), 0, image_size[0] - 1)),
                int(np.clip(round((blend_y + 0.5) * image_size[1] / max(H_grid, 1)), 0, image_size[1] - 1)),
            )
        bbox = list(_scale_bbox(bbox_hm, Hm.shape, image_size))
        snapped_point, snapped_box = self._snap_point_to_icon_anchor(point, Hm.shape, image_size)
        if snapped_point is not None:
            point = snapped_point
        if snapped_box is not None:
            bbox = snapped_box
        return {'result': True, 'source': 'fused_heatmap', 'point': point, 'bbox': list(bbox), 'score': score, 'threshold': tau}

    def _snap_point_to_icon_anchor(self, point, grid_shape, image_size):
        if point is None or image_size is None:
            return point, None
        W_img, H_img = max(1, int(image_size[0])), max(1, int(image_size[1]))
        H_g, W_g = max(1, int(grid_shape[0])), max(1, int(grid_shape[1]))
        cell_w = float(W_img) / float(W_g)
        cell_h = float(H_img) / float(H_g)
        snap_rad = 0.70 * max(cell_w, cell_h)
        px, py = float(point[0]), float(point[1])
        best_box = None
        best_sim = 0.0
        best_rank = -1e9
        items = getattr(self, 'caption_scored_result', None)
        if not isinstance(items, (list, tuple)):
            return point, None
        for it in items:
            b = it.get('bbox')
            if not b or len(b) != 4:
                continue
            sim = float(it.get('similarity_score', 0.0))
            rel = float(it.get('relevance_score', sim))
            if sim < 0.68 or rel < 0.52:
                continue
            bx1, by1, bx2, by2 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
            if (bx2 - bx1) > 0.25 * W_img or (by2 - by1) > 0.25 * H_img:
                continue
            eff_rad = (1.60 * max(cell_w, cell_h)) if sim >= 0.85 else snap_rad
            dx = max(0.0, bx1 - px, px - bx2)
            dy = max(0.0, by1 - py, py - by2)
            dist = float(np.hypot(dx, dy))
            if dist > eff_rad:
                continue
            att_sup = self._bbox_attention_support(b, image_size)
            if att_sup < 0.20 and sim < 0.85:
                continue
            rank = rel + 0.15 * att_sup - 0.20 * (dist / max(eff_rad, 1.0))
            if rank > best_rank:
                best_rank = rank
                best_sim = sim
                best_box = [int(round(bx1)), int(round(by1)), int(round(bx2)), int(round(by2))]
        if best_box is None:
            return point, None
        bx1, by1, bx2, by2 = best_box
        bcx = 0.5 * (bx1 + bx2)
        bcy = 0.5 * (by1 + by2)
        w_box = 1.0 if best_sim >= 0.85 else 0.70
        nx = int(np.clip(round(w_box * bcx + (1.0 - w_box) * px), 0, W_img - 1))
        ny = int(np.clip(round(w_box * bcy + (1.0 - w_box) * py), 0, H_img - 1))
        return (nx, ny), best_box

    def two_stage_localize(self, image, question, coarse_heatmap, image_size, fusion='cs', use_token_filter=True, token_tau_v=0.5, use_layer_filter=False, use_head_filter=True, fusion_kwargs=None, crop_pad_ratio=0.15):
        source_image = Image.open(image).convert('RGB') if isinstance(image, str) else image.convert('RGB')
        stage1_cap_items = [dict(it) for it in (getattr(self, 'caption_scored_result', None) or [])]
        stage1_ocr_items = [dict(it) for it in (getattr(self, 'ocr_scored_result', None) or [])]
        coarse = self.localize_from_heatmap(coarse_heatmap, image_size=image_size, mode='heatmap')
        coarse_point = coarse.get('point')
        if coarse_point is None:
            x1c, y1c, x2c, y2c = coarse['bbox']
            coarse_point = ((x1c + x2c) // 2, (y1c + y2c) // 2)
        W, H = image_size
        is_uhd = (W * H) > 2500000
        crop_ratio = 0.42 if is_uhd else 0.50
        crop_w = max(1, int(round(W * crop_ratio)))
        crop_h = max(1, int(round(H * crop_ratio)))
        cx, cy = int(coarse_point[0]), int(coarse_point[1])
        x1 = max(0, min(W - crop_w, cx - crop_w // 2))
        y1 = max(0, min(H - crop_h, cy - crop_h // 2))
        x2 = min(W, x1 + crop_w)
        y2 = min(H, y1 + crop_h)
        crop = source_image.crop((x1, y1, x2, y2))
        max_px = int(os.environ.get('TRIFUSE_MAX_PIXELS', '2073600') or 0)
        if max_px > 0 and (W * H > max_px):
            sc = min(2.0, float((max_px / float(max(1, crop.size[0] * crop.size[1]))) ** 0.5))
            tw = max(64, int(round(crop.size[0] * sc)))
            th = max(64, int(round(crop.size[1] * sc)))
            refined_input = crop.resize((tw, th), Image.Resampling.LANCZOS)
        else:
            refined_input = crop.resize(image_size, Image.Resampling.LANCZOS)
        rw, rh = refined_input.size
        carried_s2 = []
        for it in stage1_cap_items:
            b = it.get('bbox')
            if not b or len(b) != 4:
                continue
            bcx_1 = 0.5 * (b[0] + b[2])
            bcy_1 = 0.5 * (b[1] + b[3])
            if x1 <= bcx_1 <= x2 and y1 <= bcy_1 <= y2:
                cb = [
                    max(0, int(round((b[0] - x1) * rw / max(1, crop.size[0])))),
                    max(0, int(round((b[1] - y1) * rh / max(1, crop.size[1])))),
                    min(rw, int(round((b[2] - x1) * rw / max(1, crop.size[0])))),
                    min(rh, int(round((b[3] - y1) * rh / max(1, crop.size[1])))),
                ]
                c_copy = dict(it)
                c_copy['bbox'] = cb
                carried_s2.append(c_copy)
        carried_ocr_s2 = []
        for it in stage1_ocr_items:
            b = it.get('bbox')
            if not b or len(b) != 4:
                continue
            bcx_1 = 0.5 * (b[0] + b[2])
            bcy_1 = 0.5 * (b[1] + b[3])
            if x1 <= bcx_1 <= x2 and y1 <= bcy_1 <= y2:
                cb = [
                    max(0, int(round((b[0] - x1) * rw / max(1, crop.size[0])))),
                    max(0, int(round((b[1] - y1) * rh / max(1, crop.size[1])))),
                    min(rw, int(round((b[2] - x1) * rw / max(1, crop.size[0])))),
                    min(rh, int(round((b[3] - y1) * rh / max(1, crop.size[1])))),
                ]
                o_copy = dict(it)
                o_copy['bbox'] = cb
                carried_ocr_s2.append(o_copy)
        s2_kwargs = dict(fusion_kwargs or {})
        s2_kwargs['_is_stage2'] = True
        s2_kwargs['_carried_cap_items'] = carried_s2
        s2_kwargs['_carried_ocr_items'] = carried_ocr_s2
        fine_heatmap, fine_weights, _ = self._run_fusion_stage(
            image=refined_input,
            question=question,
            fusion=fusion,
            use_token_filter=use_token_filter,
            token_tau_v=token_tau_v,
            use_layer_filter=use_layer_filter,
            use_head_filter=use_head_filter,
            fusion_kwargs=s2_kwargs,
        )

        # Blend Stage-1 coarse spatial prior and local trust-region kernel into Stage-2
        # heatmap so boundary crops do not lose global context and jump to distant distractors.
        coarse_np = _to_np(coarse_heatmap).astype(np.float32)
        fine_np = _to_np(fine_heatmap).astype(np.float32)
        Hc, Wc = coarse_np.shape
        gx1 = max(0, min(Wc - 1, int(np.floor(x1 * Wc / max(W, 1)))))
        gy1 = max(0, min(Hc - 1, int(np.floor(y1 * Hc / max(H, 1)))))
        gx2 = max(gx1 + 1, min(Wc, int(np.ceil(x2 * Wc / max(W, 1)))))
        gy2 = max(gy1 + 1, min(Hc, int(np.ceil(y2 * Hc / max(H, 1)))))
        coarse_sub = coarse_np[gy1:gy2, gx1:gx2]
        if coarse_sub.size > 0 and fine_np.ndim == 2:
            Hf, Wf = fine_np.shape
            sub_t = torch.from_numpy(coarse_sub).float().unsqueeze(0).unsqueeze(0)
            coarse_prior_up = F.interpolate(sub_t, size=(Hf, Wf), mode='bilinear', align_corners=False).squeeze().numpy()
            if coarse_prior_up.max() > coarse_prior_up.min() + 1e-8:
                coarse_prior_up = (coarse_prior_up - coarse_prior_up.min()) / (coarse_prior_up.max() - coarse_prior_up.min() + 1e-8)
            if fine_np.max() > fine_np.min() + 1e-8:
                fine_np = (fine_np - fine_np.min()) / (fine_np.max() - fine_np.min() + 1e-8)

            # Construct Gaussian trust-region centered at Stage-1 coarse_point in crop coordinates
            rel_cx = float(cx - x1) / float(max(1, x2 - x1)) * float(Wf)
            rel_cy = float(cy - y1) / float(max(1, y2 - y1)) * float(Hf)
            yy, xx = np.meshgrid(np.arange(Hf, dtype=np.float32) + 0.5, np.arange(Wf, dtype=np.float32) + 0.5, indexing='ij')
            sigma_x = max(2.5, 0.24 * float(Wf))
            sigma_y = max(2.5, 0.24 * float(Hf))
            dist2 = ((xx - rel_cx) / sigma_x) ** 2 + ((yy - rel_cy) / sigma_y) ** 2
            trust_kernel = np.exp(-0.5 * dist2).astype(np.float32)

            fine_gated = fine_np * ((0.50 + 0.50 * trust_kernel) if is_uhd else (0.35 + 0.65 * trust_kernel))
            if fine_gated.max() > fine_gated.min() + 1e-8:
                fine_gated = (fine_gated - fine_gated.min()) / (fine_gated.max() - fine_gated.min() + 1e-8)
            w_fine = 0.72 if is_uhd else 0.55
            blended_fine = w_fine * fine_gated + (1.0 - w_fine) * (coarse_prior_up * (0.5 + 0.5 * trust_kernel))
        else:
            blended_fine = fine_np

        fine = self.localize_from_heatmap(blended_fine, image_size=refined_input.size, mode='heatmap')
        sx = crop.size[0] / max(refined_input.size[0], 1)
        sy = crop.size[1] / max(refined_input.size[1], 1)
        fine_bbox = fine.get('bbox')
        if fine_bbox is not None:
            fine['bbox'] = [
                int(round(fine_bbox[0] * sx + x1)),
                int(round(fine_bbox[1] * sy + y1)),
                int(round(fine_bbox[2] * sx + x1)),
                int(round(fine_bbox[3] * sy + y1)),
            ]
        fine_point = fine.get('point')
        if fine_point is not None:
            fine['point'] = (int(round(fine_point[0] * sx + x1)), int(round(fine_point[1] * sy + y1)))

        # Guard against excessive local-crop drift relative to Stage-1 coarse center
        if fine.get('point') is not None:
            fx, fy = fine['point']
            drift = float(np.hypot(float(fx - cx), float(fy - cy)))
            if drift > 0.14 * float(max(W, H)):
                fine['point'] = (int(round(0.75 * cx + 0.25 * fx)), int(round(0.75 * cy + 0.25 * fy)))
                if coarse.get('bbox') is not None:
                    fine['bbox'] = list(coarse['bbox'])
        fine['source'] = 'two_stage_fused_heatmap'
        fine['coarse_bbox'] = coarse.get('bbox')
        fine['coarse_point'] = coarse_point
        fine['crop_bbox'] = [int(x1), int(y1), int(x2), int(y2)]
        fine['crop_resized_size'] = [int(refined_input.size[0]), int(refined_input.size[1])]
        fine['stage2_modal_weights'] = np.asarray(fine_weights).tolist()
        return fine
    def get_ocr_caption(self, image, question, attn_fused_shape, filtered_query_tokens=None, g_bbox=None, orig_size=None, enable_rerank=True, carried_items=None, carried_ocr_items=None, is_stage2=False):
        if is_stage2:
            from .modal_heatmaps import _project_regions_to_grid
            w_st, h_st = image.size if isinstance(image, Image.Image) else (orig_size or (1000, 1000))
            sx_c = (float(w_st) / float(max(1, orig_size[0]))) if orig_size else 1.0
            sy_c = (float(h_st) / float(max(1, orig_size[1]))) if orig_size else 1.0
            def _scale_items(items_in):
                out = []
                for it in (items_in or []):
                    ic = dict(it)
                    b = ic.get('bbox')
                    if b and len(b) == 4 and (abs(sx_c - 1.0) > 1e-4 or abs(sy_c - 1.0) > 1e-4):
                        ic['bbox'] = [int(round(b[0]*sx_c)), int(round(b[1]*sy_c)), int(round(b[2]*sx_c)), int(round(b[3]*sy_c))]
                    out.append(ic)
                return out
            s2_ocr = _scale_items(carried_ocr_items)
            s2_cap = _scale_items(carried_items)
            if any(float(x.get('similarity_score', 0.0)) >= 0.85 for x in s2_cap):
                s2_ocr = []
            self.ocr_scored_result = s2_ocr
            self.ocr_heatmap = _project_regions_to_grid(w_st, h_st, attn_fused_shape, s2_ocr, is_caption=False) if s2_ocr else np.zeros((int(attn_fused_shape[0]), int(attn_fused_shape[1])), dtype=np.float32)
            self.ocr_meta = {'peak': float(self.ocr_heatmap.max())}
            self.caption_scored_result = s2_cap
            self.caption_heatmap = _project_regions_to_grid(w_st, h_st, attn_fused_shape, s2_cap, is_caption=True) if s2_cap else np.zeros((int(attn_fused_shape[0]), int(attn_fused_shape[1])), dtype=np.float32)
            self.caption_meta = {'peak': float(self.caption_heatmap.max())}
            return
        self.ocr_heatmap, self.ocr_scored_result, self.ocr_meta = ocr_heatmap(
            get_ocr_engine,
            image,
            question,
            filtered_query_tokens,
            attn_fused_shape,
            return_meta=True,
        )
        self.caption_heatmap, self.caption_scored_result, self.caption_meta = caption_heatmap(
            image,
            question,
            filtered_query_tokens,
            attn_fused_shape,
            return_meta=True,
            ocr_results=self.ocr_scored_result,
            model_scale=self._model_scale(),
            orig_size=orig_size,
            enable_rerank=enable_rerank,
            carried_items=carried_items,
        )

    _QUERY_STOPWORDS = {
        'a', 'an', 'the', 'this', 'that', 'these', 'those', 'to', 'of', 'in',
        'on', 'at', 'by', 'for', 'with', 'from', 'into', 'onto', 'and', 'or',
        'is', 'are', 'be', 'as', 'it', 'its', 'please', 'can', 'you', 'i',
        'want', 'need', 'would', 'like', 'click', 'tap', 'press', 'select',
        'choose', 'open', 'find', 'locate', 'go', 'turn', 'switch', 'button',
        'icon', 'option', 'item', 'area', 'section', 'page', 'screen', 'window',
    }

    @torch.no_grad()
    def _is_content_token(self, token_id, token_str, drop_stopwords=True):
        """
        Quick heuristic to drop punctuation/special/stopword tokens when selecting query tokens.
        """
        if token_id in getattr(self.processor.tokenizer, 'all_special_ids', []):
            return False
        if not token_str:
            return False
        cleaned = token_str.replace('Ġ', '').replace('▁', '').strip()
        if not cleaned:
            return False
        if cleaned in {'<im_start>', '<im_end>'}:
            return False
        if cleaned[0] == '<' and cleaned[-1] == '>':
            return False
        if all((ch in string.punctuation for ch in cleaned)):
            return False
        low = cleaned.strip(string.punctuation).lower()
        if not low:
            return False
        if drop_stopwords and low in self._QUERY_STOPWORDS:
            return False
        return True

    def _select_query_tokens(self, inputs, outputs, image, question, mode='auto', topk=3, tau_v=0.5):
        """
        Select query token indices for grounding attention.

        Returns:
            indices (List[int]), weights (List[float])
        """
        topk = max(1, int(topk))
        pos, pos_end = self._get_image_token_span(inputs)
        seq_len = inputs['input_ids'].shape[1]
        token_ids = inputs['input_ids'][0]
        question_span = self._question_token_span(token_ids.tolist(), question, pos_end)
        if question_span is not None:
            candidate_start, candidate_end = question_span
        else:
            question_end_pos = (seq_len - 1) if image is None else self._get_question_end_position(inputs, image, question)
            candidate_start, candidate_end = pos_end + 1, question_end_pos
        fallback_idx = max(candidate_start, min(seq_len - 1, candidate_end - 1))
        if fallback_idx < pos_end:
            fallback_idx = min(seq_len - 1, max(pos_end, fallback_idx))
        use_visual = mode in {'auto', 'visual_sink'}
        hidden_states = getattr(outputs, 'hidden_states', None)
        if not use_visual or hidden_states is None or len(hidden_states) < 2:
            return ([fallback_idx], [1.0])
        candidate_indices = []
        for idx in range(candidate_start, candidate_end):
            tid = int(token_ids[idx])
            tok = self.processor.tokenizer.decode([tid], skip_special_tokens=False)
            if not self._is_content_token(tid, tok, drop_stopwords=True):
                continue
            candidate_indices.append(idx)
        if not candidate_indices:
            for idx in range(candidate_start, candidate_end):
                tid = int(token_ids[idx])
                tok = self.processor.tokenizer.decode([tid], skip_special_tokens=False)
                if self._is_content_token(tid, tok, drop_stopwords=False):
                    candidate_indices.append(idx)
        if not candidate_indices:
            return ([fallback_idx], [1.0])
        num_layers = len(hidden_states)
        start_layer = max(1, num_layers - 3)
        selected_layers = list(range(start_layer, num_layers))
        scores = {}
        eps = 1e-06
        for layer_idx in selected_layers:
            layer_hidden = torch.nan_to_num(hidden_states[layer_idx][0].float(), nan=0.0, posinf=0.0, neginf=0.0)
            if pos_end <= pos:
                continue
            vis_tokens = layer_hidden[pos:pos_end]
            if vis_tokens.numel() == 0:
                continue
            vis_tokens = F.normalize(vis_tokens, dim=-1)
            k_vis = max(4, min(16, int(vis_tokens.size(0) // 64) or 4))
            k_vis = min(k_vis, int(vis_tokens.size(0)))
            for idx in candidate_indices:
                h_q = F.normalize(layer_hidden[idx], dim=-1)
                cos = F.cosine_similarity(h_q.unsqueeze(0), vis_tokens, dim=-1)
                cos_min, cos_max = cos.min(), cos.max()
                cos_norm = (cos - cos_min) / (cos_max - cos_min + eps)
                top_idx = torch.topk(cos, k=k_vis).indices
                mean_val = cos.mean()
                top_vals = torch.where(cos_norm[top_idx] >= float(tau_v), cos[top_idx], mean_val) if float(tau_v) > 0.0 else cos[top_idx]
                score = float((top_vals.mean() + 0.5 * (top_vals.mean() - mean_val)).clamp_min(0.0).item())
                scores[idx] = scores.get(idx, 0.0) + score
        if not scores:
            return ([fallback_idx], [1.0])
        sorted_items = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        selected = sorted_items[:min(topk, len(sorted_items))]
        # Ensure the final content token in the causal sequence is represented so
        # attention heads receive full left-to-right instruction context.
        last_cand_idx = candidate_indices[-1]
        selected_ids = [idx for idx, _ in selected]
        if last_cand_idx not in selected_ids and last_cand_idx in scores:
            if len(selected) >= topk and len(selected) > 1:
                selected[-1] = (last_cand_idx, max(scores[last_cand_idx], selected[0][1] * 0.5))
            else:
                selected.append((last_cand_idx, max(scores[last_cand_idx], selected[0][1] * 0.5)))
        weights = torch.tensor([max(s, 0.0) for _, s in selected], dtype=torch.float32)
        if float(weights.sum()) <= eps:
            weights = torch.ones_like(weights)
        weights = (weights / weights.sum()).tolist()
        indices = [idx for idx, _ in selected]
        return (indices, weights)
