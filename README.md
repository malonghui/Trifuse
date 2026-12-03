<div align="center">

# Trifuse
### Enhancing Attention-Based GUI Grounding via Multimodal Fusion

**ICML 2026**

Longhui Ma\* · Di Zhao\* · Siwei Wang · Zhao Lv · Miao Wang

National University of Defense Technology · Intelligent Game and Decision Lab, Academy of Military Sciences

\* Equal contribution

[Quick Start](#quick-start) · [Paper Results](#paper-results) · [Citation](#citation)

</div>

Official inference implementation of **Trifuse**, a training-free framework that grounds natural-language instructions to GUI elements by combining **MLLM attention**, **OCR text**, and **icon-caption semantics**. Trifuse requires no task-specific fine-tuning on GUI grounding datasets.

![Overview of the Trifuse framework](assets/framework.png)

## Highlights

- **Complementary spatial cues.** Attention identifies task-relevant regions; OCR and icon captions provide explicit textual and semantic anchors.
- **Consensus-SinglePeak fusion.** Cross-modal agreement and supported modality-specific peaks produce a sharper localization map.
- **Coarse-to-fine grounding.** One crop-and-zoom refinement maps the final prediction back to the original screenshot.

## Quick start

### 1. Environment setup

```bash
conda env create -f environment.yml
conda activate trifuse
pip install -e .
```

### 2. CLI inference

Prepare the OmniParser icon detector (`icon_detect/model.pt`), Florence-2 caption checkpoint (`icon_caption`), and `BAAI/bge-m3`, then run:

```bash
python -m trifuse --image /path/to/screenshot.png --query "Click the search button" --icon-detector weights/icon_detect/model.pt --caption-model weights/icon_caption --output outputs/prediction.json --visualization outputs/prediction.png
```

The default backbone is `Qwen/Qwen2.5-VL-3B-Instruct`. Use `--model Qwen/Qwen2.5-VL-7B-Instruct` or a local checkpoint path to select a different Qwen2.5-VL model.

### 3. Python API

Set `TRIFUSE_ICON_DETECTOR`, `FLORENCE_MODEL_PATH`, and `BGE_MODEL_PATH` before running:

```python
import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from trifuse import Trifuse

model_id = "Qwen/Qwen2.5-VL-3B-Instruct"
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    model_id,
    device_map="auto",
    torch_dtype=(torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if torch.cuda.is_available() else torch.float32,
    attn_implementation="eager",
).eval()
processor = AutoProcessor.from_pretrained(model_id)
grounder = Trifuse(model, processor).eval()
prediction = grounder.ground("/path/to/screenshot.png", "Click the search button")
print(prediction["point"])  # (x, y), pixels in the original screenshot
```

`bbox` is `[x1, y1, x2, y2]` in original-image pixels, and `point` is the predicted `(x, y)` click coordinate.

## Paper results

| Backbone | ScreenSpot | ScreenSpot-v2 | ScreenSpot-Pro |
|---|---:|---:|---:|
| Trifuse / Qwen2.5-VL-3B | 81.1 | 82.6 | 18.9 |
| Trifuse / Qwen2.5-VL-7B | 86.2 | 86.9 | 29.7 |

## Repository structure

```text
trifuse/
  core.py              # Attention extraction, CS fusion, two-stage localization
  attention_utils.py   # Tensor conversion and patch-grid helpers
  modal_heatmaps.py    # OCR and caption relevance projected to the patch grid
  icon_models.py       # Icon detection, caption inference, and semantic reranking
  heatmap_utils.py     # Heatmap stabilization and connected components
  cli.py               # Single-image inference and visualization
assets/framework.png   # Framework figure from the paper
environment.yml        # Conda environment bootstrap
requirements.txt       # Python dependencies
```

## Acknowledgements

Trifuse builds on [Qwen2.5-VL](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct), [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR), [OmniParser](https://github.com/microsoft/OmniParser), [Florence-2](https://huggingface.co/microsoft/Florence-2-base), and [BGE-M3](https://huggingface.co/BAAI/bge-m3). External models and libraries retain their respective licenses.

## Citation

```bibtex
@inproceedings{ma2026trifuse,
  title     = {Trifuse: Enhancing Attention-Based GUI Grounding via Multimodal Fusion},
  author    = {Ma, Longhui and Zhao, Di and Wang, Siwei and Lv, Zhao and Wang, Miao},
  booktitle = {International Conference on Machine Learning},
  year      = {2026}
}
```
