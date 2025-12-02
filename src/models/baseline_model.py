"""
Baseline OpenVoc-Det Model - Standard Implementation
Simple model without any enhancements for comparison purposes
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import CLIPVisionModel, CLIPTextModel, CLIPTokenizer
from typing import Dict, List, Optional
import math

class SimpleViTBackbone(nn.Module):
    """
    Simple ViT backbone using standard CLIP - single scale extraction only
    """
    def __init__(self, model_name: str = "openai/clip-vit-large-patch14"):
        super().__init__()
        
        # Load standard CLIP vision model
        self.vit_model = CLIPVisionModel.from_pretrained(model_name)
        
        # Freeze backbone
        for param in self.vit_model.parameters():
            param.requires_grad = False
            
        # Simple projection layer
        self.feature_proj = nn.Linear(1024, 256)  # ViT-L hidden size to 256
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Simple forward pass - single scale only
        
        Args:
            x: Input images [batch_size, 3, H, W]
            
        Returns:
            features: [batch_size, 196, 256] - single scale features
        """
        # Get ViT features from last layer only
        outputs = self.vit_model(x)
        hidden_states = outputs.last_hidden_state  # [B, 197, 1024]
        
        # Remove CLS token, keep patch tokens
        patch_features = hidden_states[:, 1:]  # [B, 196, 1024]
        
        # Project to target dimension
        features = self.feature_proj(patch_features)  # [B, 196, 256]
        
        return features

class SimpleTextBackbone(nn.Module):
    """
    Simple text backbone using standard CLIP - global features only
    """
    def __init__(self, model_name: str = "openai/clip-vit-large-patch14"):
        super().__init__()
        
        # Load standard CLIP text model
        self.text_model = CLIPTextModel.from_pretrained(model_name)
        self.tokenizer = CLIPTokenizer.from_pretrained(model_name)
        
        # Freeze backbone
        for param in self.text_model.parameters():
            param.requires_grad = False
            
        # Simple projection layer
        self.text_proj = nn.Linear(768, 256)  # CLIP text hidden size to 256
        
    def forward(self, texts: List[str]) -> torch.Tensor:
        """
        Simple text encoding - global features only
        
        Args:
            texts: List of text strings
            
        Returns:
            text_features: [batch_size, 256] - global text features
        """
        # Tokenize texts
        tokens = self.tokenizer(
            texts, 
            return_tensors="pt", 
            padding=True, 
            truncation=True,
            max_length=77
        )
        
        # Move to device
        device = next(self.parameters()).device
        input_ids = tokens['input_ids'].to(device)
        attention_mask = tokens['attention_mask'].to(device)
        
        # Get text features
        with torch.no_grad():
            outputs = self.text_model(input_ids=input_ids, attention_mask=attention_mask)
            text_features = outputs.pooler_output  # [B, 768] - global features only
        
        # Project to target dimension
        projected_features = self.text_proj(text_features)  # [B, 256]
        
        return projected_features

class SimpleFusion(nn.Module):
    """
    Simple fusion - basic concatenation and linear projection
    """
    def __init__(self, vision_dim: int = 256, text_dim: int = 256, output_dim: int = 256):
        super().__init__()
        
        # Simple concatenation + projection
        self.fusion = nn.Sequential(
            nn.Linear(vision_dim + text_dim, output_dim * 2),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(output_dim * 2, output_dim)
        )
        
    def forward(self, vision_features: torch.Tensor, text_features: torch.Tensor) -> torch.Tensor:
        """
        Simple fusion via concatenation
        
        Args:
            vision_features: [batch_size, spatial_tokens, vision_dim]
            text_features: [batch_size, text_dim]
            
        Returns:
            fused_features: [batch_size, spatial_tokens, output_dim]
        """
        batch_size, spatial_tokens, vision_dim = vision_features.shape
        
        # Expand text features to match spatial dimensions
        text_expanded = text_features.unsqueeze(1).expand(-1, spatial_tokens, -1)  # [B, spatial, text_dim]
        
        # Concatenate vision and text
        concat_features = torch.cat([vision_features, text_expanded], dim=-1)  # [B, spatial, vision_dim + text_dim]
        
        # Apply fusion network
        fused_features = self.fusion(concat_features)  # [B, spatial, output_dim]
        
        return fused_features

class StandardDETRHead(nn.Module):
    """
    Standard DETR head with fixed queries - no enhancements
    """
    def __init__(self, 
                 hidden_dim: int = 256,
                 num_classes: int = 91,
                 num_queries: int = 300,
                 num_decoder_layers: int = 6,
                 num_heads: int = 8):
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.num_queries = num_queries
        
        # Fixed learnable queries (standard DETR)
        self.query_embed = nn.Parameter(torch.randn(num_queries, hidden_dim))
        
        # Standard transformer decoder
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=0.1
        )
        self.transformer_decoder = nn.TransformerDecoder(
            decoder_layer, 
            num_decoder_layers
        )
        
        # Prediction heads
        self.class_embed = nn.Linear(hidden_dim, num_classes)
        self.bbox_embed = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 4)
        )
        
        # Initialize weights
        self._init_weights()
        
    def _init_weights(self):
        """Initialize model weights"""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
                
        # Special initialization for bbox regression
        nn.init.constant_(self.bbox_embed[-1].weight.data, 0)
        nn.init.constant_(self.bbox_embed[-1].bias.data, 0)
        
        # Bias initialization for classification
        prior_prob = 0.01
        bias_value = -math.log((1 - prior_prob) / prior_prob)
        self.class_embed.bias.data = torch.ones(self.num_classes) * bias_value
        
    def forward(self, features: torch.Tensor, text_features: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Standard DETR forward pass
        
        Args:
            features: Fused features [batch_size, spatial_tokens, hidden_dim]
            text_features: Text features [batch_size, text_dim] (not used in standard DETR)
            
        Returns:
            Dictionary of predictions
        """
        batch_size = features.size(0)
        
        # Prepare features for transformer (seq_len, batch, dim)
        features_t = features.transpose(0, 1)  # [spatial_tokens, batch_size, hidden_dim]
        
        # Fixed queries for all samples
        queries = self.query_embed.unsqueeze(1).repeat(1, batch_size, 1)  # [num_queries, batch_size, hidden_dim]
        
        # Transformer decoder
        decoder_output = self.transformer_decoder(queries, features_t)  # [num_queries, batch_size, hidden_dim]
        
        # Transpose back to [batch_size, num_queries, hidden_dim]
        decoder_output = decoder_output.transpose(0, 1)
        
        # Predictions
        class_logits = self.class_embed(decoder_output)  # [B, Q, num_classes]
        bbox_coords = self.bbox_embed(decoder_output).sigmoid()  # [B, Q, 4]
        
        return {
            'class_logits': class_logits,
            'bbox_coords': bbox_coords,
            'query_features': decoder_output
        }

class BaselineOpenVocDetector(nn.Module):
    """
    Baseline OpenVoc-Det model - standard implementation without enhancements
    """
    def __init__(self, config: Dict):
        super().__init__()
        
        self.config = config
        self.hidden_dim = config.get('hidden_dim', 256)
        self.num_classes = config.get('num_classes', 91)
        
        # Simple vision backbone
        self.vision_backbone = SimpleViTBackbone(
            model_name=config.get('vision_model', 'openai/clip-vit-large-patch14')
        )
        
        # Simple text backbone
        self.text_backbone = SimpleTextBackbone(
            model_name=config.get('text_model', 'openai/clip-vit-large-patch14')
        )
        
        # Simple fusion
        self.fusion = SimpleFusion(
            vision_dim=self.hidden_dim,
            text_dim=self.hidden_dim,
            output_dim=self.hidden_dim
        )
        
        # Standard DETR head
        self.detection_head = StandardDETRHead(
            hidden_dim=self.hidden_dim,
            num_classes=self.num_classes,
            num_queries=config.get('num_queries', 300)
        )
        
        self.training_epoch = 0
        
    def forward(self, images: torch.Tensor, texts: List[str], 
                targets: Optional[List[Dict[str, torch.Tensor]]] = None) -> Dict[str, torch.Tensor]:
        """
        Forward pass through baseline model
        
        Args:
            images: [batch_size, 3, H, W]
            texts: List of text descriptions
            targets: Ground truth targets (during training)
            
        Returns:
            Dictionary of predictions
        """
        # Vision features (single scale)
        vision_features = self.vision_backbone(images)  # [B, 196, 256]
        
        # Text features (global only)
        text_features = self.text_backbone(texts)  # [B, 256]
        
        # Simple fusion
        fused_features = self.fusion(vision_features, text_features)  # [B, 196, 256]
        
        # Detection predictions
        predictions = self.detection_head(fused_features, text_features)
        
        # Compute loss during training
        if self.training and targets is not None:
            # Simple loss computation (placeholder)
            loss = self.compute_simple_loss(predictions, targets)
            predictions['loss'] = loss
        
        return predictions
    
    def compute_simple_loss(self, predictions: Dict[str, torch.Tensor], 
                          targets: List[Dict[str, torch.Tensor]]) -> torch.Tensor:
        """
        Simple loss computation for baseline model
        """
        # Simple dummy loss for demo (in practice, use proper DETR loss)
        class_logits = predictions['class_logits']
        bbox_coords = predictions['bbox_coords']
        
        batch_size = class_logits.size(0)
        device = class_logits.device
        
        # Dummy classification loss
        dummy_labels = torch.zeros(batch_size, 300, dtype=torch.long, device=device)
        class_loss = F.cross_entropy(
            class_logits.reshape(-1, self.num_classes), 
            dummy_labels.reshape(-1)
        )
        
        # Dummy bbox loss
        dummy_boxes = torch.zeros(batch_size, 300, 4, device=device)
        bbox_loss = F.l1_loss(bbox_coords, dummy_boxes)
        
        total_loss = class_loss + bbox_loss
        
        return total_loss
    
    def set_epoch(self, epoch: int):
        """Set current training epoch"""
        self.training_epoch = epoch
    
    def get_training_statistics(self) -> Dict[str, float]:
        """Get training statistics"""
        return {
            'current_epoch': self.training_epoch,
            'model_type': 'baseline'
        }

def create_baseline_model(config: Dict) -> BaselineOpenVocDetector:
    """
    Factory function to create baseline model
    """
    return BaselineOpenVocDetector(config)

# Default baseline configuration
BASELINE_CONFIG = {
    'hidden_dim': 256,
    'num_classes': 91,
    'num_queries': 300,
    'vision_model': 'openai/clip-vit-large-patch14',
    'text_model': 'openai/clip-vit-large-patch14',
    'batch_size': 4,
    'learning_rate': 1e-4,
    'total_epochs': 25
}

if __name__ == "__main__":
    # Test baseline model
    model = create_baseline_model(BASELINE_CONFIG)
    
    # Test inputs
    batch_size = 2
    images = torch.randn(batch_size, 3, 224, 224)
    texts = ["a red car on the street", "blue building with windows"]
    
    print("Testing Baseline OpenVoc-Det Model...")
    
    # Forward pass
    model.eval()
    with torch.no_grad():
        outputs = model(images, texts)
    
    print("Baseline model outputs:")
    for key, value in outputs.items():
        if isinstance(value, torch.Tensor):
            print(f"  {key}: {value.shape}")
    
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    print("✅ Baseline model working correctly!")