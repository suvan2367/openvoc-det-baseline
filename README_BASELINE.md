# 🔵 OpenVoc-Det Baseline Model

**Standard OpenVoc-Det without any enhancements - for comparison purposes**

---

## 📋 **Baseline Model Specifications**

### **Purpose**: 
- Provide fair comparison baseline against enhanced model
- Use same backbone models (CLIP ViT-L/14) but without advanced features
- Identical training conditions for valid comparison

### **Architecture**:
- **Vision Backbone**: Standard CLIP ViT-L/14 (single-scale extraction)
- **Text Backbone**: Standard CLIP Text Encoder (global features only)
- **Fusion**: Simple concatenation + linear projection
- **Detection Head**: Standard DETR with fixed queries
- **Tasks**: Detection only (no multi-task learning)
- **Learning**: Standard training (no curriculum/progressive learning)

---

## 🏗️ **Model Components**

### **Vision Processing**:
- Single-scale feature extraction from last ViT layer
- No Feature Pyramid Network (FPN)
- No deformable convolutions
- No multi-scale fusion

### **Text Processing**:
- Global text embeddings only
- No hierarchical processing (word/phrase/sentence)
- No context-aware templates
- No adaptive text understanding

### **Fusion**:
- Simple concatenation of vision + text features
- Linear projection to target dimension
- No attention mechanisms
- No gated fusion

### **Detection**:
- Standard DETR architecture
- Fixed 300 learnable queries
- No uncertainty quantification
- No confidence calibration

---

## 📊 **Comparison with Enhanced Model**

| **Feature** | **Baseline** | **Enhanced** |
|-------------|--------------|--------------|
| Vision Scales | 1 scale | 4 scales |
| Text Levels | Global only | Word→Phrase→Sentence |
| Fusion Type | Concatenation | Hierarchical Attention |
| Uncertainty | None | Epistemic + Aleatoric |
| Multi-task | Detection only | 3 tasks |
| Parameters | ~428M | ~455M |
| Memory Usage | 8-10GB | 11-14GB |
| Expected mAP | 35-40% | 50-55% |

---

## 🚀 **Training Instructions**

### **Setup**:
```python
# Use same COCO dataset and environment as enhanced model
# Training conditions identical except for model architecture
```

### **Training Command**:
```python
!python train_baseline_t4.py
```

### **Expected Results**:
- Training time: ~2 hours
- Final mAP: 35-40%
- Memory usage: 8-10GB
- Stable but limited performance

---

This baseline model provides a fair comparison point to demonstrate the effectiveness of the architectural enhancements in the enhanced model.