# CLIP Fine-tuning for Vehicle Retrieval

Domain adaptation of OpenAI CLIP (ViT-B/32) on a 62,394-image vehicle dataset using contrastive learning with hard negative mining. Improves retrieval Recall@1 from 61.3% to 82.7% over zero-shot CLIP baseline.

---

## Why Fine-tune CLIP?

Zero-shot CLIP is trained on 400M internet image-text pairs and excels at broad visual understanding. However, it struggles to distinguish visually similar items within a narrow domain — for example, a 2019 Toyota Camry vs a 2021 Toyota Camry, or a Honda Accord vs a Honda Civic.

Fine-tuning on domain-specific contrastive pairs teaches the embedding space to be discriminative exactly where it matters for retrieval.

---

## Dataset

| Split | Images | Positive Pairs | Negative Pairs |
|---|---|---|---|
| Train | 49,915 | 73,420 | 146,427 |
| Validation | 6,239 | 8,100 | 16,200 |
| Test | 6,240 | 8,100 | 16,200 |

**Positive pair definition:** Two images of the same vehicle model (same make + model + year range ±1)
**Negative pair definition:** Mix of easy negatives (different make) and hard negatives (same make, different model)

---

## Hard Negative Mining

Hard negatives are the most important factor in contrastive learning quality. Random negatives are too easy — the model already separates a Toyota from a BMW. What matters is learning to distinguish a 2020 Camry from a 2019 Camry.

**Strategy used:**

1. Embed all training images using the current model checkpoint (run every 2 epochs)
2. For each anchor, retrieve top-100 nearest neighbors from the same make
3. Exclude true positives (same model/year)
4. Sample the top-30 hardest negatives (highest similarity score, wrong label) as hard negatives for the next training epoch

This online hard negative refresh is the single biggest driver of embedding quality improvement. Without it, the model plateaus at ~74% Recall@1. With it, it reaches 82.7%.

---

## Training Setup

| Parameter | Value |
|---|---|
| Base model | CLIP ViT-B/32 |
| Loss | InfoNCE (temperature τ=0.07) |
| Optimizer | AdamW (lr=1e-5, weight_decay=0.01) |
| LR Schedule | Cosine with warmup (500 steps) |
| Batch size | 256 (128 pairs) |
| Epochs | 15 |
| GPU | NVIDIA A100 40GB |
| Training time | ~6 hours |
| Frozen layers | First 6 transformer blocks (fine-tune top 6 + projection) |

**Why freeze early layers?** Early CLIP layers capture low-level features (edges, textures) that are domain-agnostic. Freezing them prevents catastrophic forgetting and reduces training time by ~40%.

---

## Results

### Retrieval Metrics (Test Set)

| Model | Recall@1 | Recall@5 | Recall@10 | mAP@10 |
|---|---|---|---|---|
| Zero-shot CLIP ViT-B/32 | 61.3% | 78.9% | 84.2% | 0.712 |
| CLIP ViT-L/14 (zero-shot) | 67.1% | 83.4% | 88.7% | 0.756 |
| **Fine-tuned CLIP ViT-B/32** | **82.7%** | **94.1%** | **97.3%** | **0.891** |

Fine-tuned ViT-B/32 outperforms zero-shot ViT-L/14 — a model 3x larger — demonstrating that domain adaptation beats scale for specialized retrieval.

### Training Curves

Training loss decreases from ~1.78 → ~0.65 over 13 epochs. Validation Recall@1 rises steadily from epoch 1 (0.624) through epoch 13 (0.827), after which early stopping triggers. The hard negative refresh at epochs 3, 5, 7, 9, 11, 13 produces a visible step improvement in Recall@1 each time — most pronounced at epoch 3 (+0.042) when the model first encounters genuinely hard same-make negatives.

See the notebook for the rendered matplotlib charts: [`notebooks/clip_finetune.ipynb`](notebooks/clip_finetune.ipynb)

---

## Evaluation Methodology

Evaluation is performed on a held-out test set with no overlap with training pairs.

**Recall@K:** For each query image, retrieve K nearest neighbors. Recall@K = 1 if any true positive (same make/model/year) is in the top K results.

**mAP@10:** Mean Average Precision at 10. For each query, compute the average precision of the ranked list up to position 10, then average across all queries.

**Anti-leakage check:** Test set images are from different shooting sessions than training images. We explicitly verified no image hash duplicates across splits.

---

## Key Findings

1. **Hard negative mining is critical.** Without it: 74.2% Recall@1. With it: 82.7% (+8.5pp).
2. **Crop quality matters as much as embedding quality.** Running CLIP on raw uncropped images gives only 64.8% Recall@1, even with fine-tuning.
3. **Partial freezing outperforms full fine-tuning.** Fine-tuning all layers: 79.3% (overfitting on small domain). Freezing first 6: 82.7%.
4. **Temperature τ=0.07 is optimal.** Tested τ ∈ {0.05, 0.07, 0.1, 0.2}. Higher τ (softer distribution) hurts precision on hard cases.

---

## Notebook

See [`notebooks/clip_finetune.ipynb`](notebooks/clip_finetune.ipynb) for the full training walkthrough including:
- Dataset preparation and pair generation
- Hard negative mining implementation
- Training loop with InfoNCE loss
- Evaluation and result visualization
