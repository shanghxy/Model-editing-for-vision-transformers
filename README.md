# RefineViT

Official implementation of the NeurIPS 2025 paper **"Model Editing for Vision Transformers"**.

## Method

RefineViT corrects misclassified images by learning a lightweight linear projection on top of a frozen ViT classifier. The edit optimizes a cross-entropy loss on the target class and a KL divergence term to preserve predictions on unrelated images.

## Requirements

```bash
pip install -r requirements.txt
```

## Note

This is a research prototype. Data preprocessing scripts and dataset preparation are not included in this release.
