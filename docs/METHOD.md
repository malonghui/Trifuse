# How Trifuse works

Trifuse maps a screenshot and a natural-language instruction to an image-space click point. It uses pretrained models without task-specific GUI grounding fine-tuning.

## 1. Attention modality

Qwen2.5-VL processes the screenshot and instruction with explicit attention outputs. Content query tokens are filtered and ranked by visual relevance from late hidden states. The default path ranks attention heads by spatial entropy over connected regions (rejecting corner/single-patch attention sinks) and aggregates the top six heads across query tokens. A heatmap stabilization step combines the response with a boundary-replicated positive discrete Laplacian.

## 2. Text and icon anchors

PP-OCRv4 supplies recognized text boxes and confidence values. An icon detector supplies icon regions, and Florence-2 describes the cropped icons. BGE-M3 and lexical token matching measure semantic relevance between the instruction/query tokens and each text or caption, weighted by detection/recognition confidence.

Each kept region is projected onto the visual patch grid with a center-weighted Gaussian kernel so that the text and icon heatmaps share the attention map's patch grid.

## 3. Consensus-SinglePeak fusion

The three normalized maps form a cross-modal consensus map gated by modality reliability. For each modality, local maxima above 0.8 times that modality's maximum (or quantile `q=0.8` with floor `tau_min=0.35`) are candidate peaks. At each candidate, the other modalities provide neighborhood support. A sigmoid with `alpha=10` and `beta=2` turns this support into an amplification factor controlled by `lambda_enhance=0.5`.

The final map combines the consensus map with the supported single-modality peaks and reliability-weighted base maps, then normalizes the result to `[0, 1]`.

The public API retains optional fusion/localization switches from the implementation, but the CLI uses the paper path: CS fusion, token and head filtering, and two-stage localization. No ablation runners are distributed.

## 4. Two-stage localization

The coarse fused-map prediction centers a local crop on the original screenshot, clipped to image boundaries. The crop is resized and the fusion pipeline runs once more, combined with the coarse spatial trust region. A thresholded connected component around the fine heatmap peak determines the final region, and its energy-weighted centroid and bounding box are transformed back into the original screenshot's pixel coordinates.

## Output

| Field | Meaning |
|---|---|
| `point` | `[x, y]` click point in original-image pixels |
| `bbox` | `[x1, y1, x2, y2]` heatmap component region in original-image pixels |
| `source` | Localization path used |
| `score` | Normalized heatmap peak, not a calibrated probability |
| `result` | Indicates that the procedure produced coordinates, not correctness or target presence |
| `crop_bbox` | Refinement crop in the original screenshot |
| `coarse_point` | First-stage click point |
| `modal_weights` | Reliability-normalized modality weights for attention, OCR, and caption |

Trifuse always produces a coordinate prediction. It does not implement a reliable no-target / abstention classifier. Performance depends on the attention backbone, OCR quality, icon detection, and caption quality; errors in these components propagate to the fused map.
