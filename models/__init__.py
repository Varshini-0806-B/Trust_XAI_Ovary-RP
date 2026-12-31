"""Model architectures package for segmentation, baselines, Hybrid, and Seg-Guided Hybrid CNN-ViT."""

from models.attention_unet import AttentionGate, AttentionUNet
from models.classifiers import SUPPORTED_BASELINES, BaselineClassifier, build_baseline_model
from models.hybrid_cnn_vit import (
    CrossAttentionGatedFusion,
    HybridCNNViT,
    build_hybrid_model,
)
from models.seg_guided_hybrid import (
    SegGuidedHybridCNNViT,
    SegGuidedTriStreamFusion,
    build_seg_guided_hybrid_model,
    predict_end_to_end,
)

__all__ = [
    "AttentionGate",
    "AttentionUNet",
    "BaselineClassifier",
    "CrossAttentionGatedFusion",
    "HybridCNNViT",
    "SUPPORTED_BASELINES",
    "SegGuidedHybridCNNViT",
    "SegGuidedTriStreamFusion",
    "build_baseline_model",
    "build_hybrid_model",
    "build_seg_guided_hybrid_model",
    "predict_end_to_end",
]
