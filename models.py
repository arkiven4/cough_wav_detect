import torch, math
from torch import Tensor
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.hub import load_state_dict_from_url
from einops import rearrange, repeat
from einops.layers.torch import Rearrange
from pretrain_models.opera_models import Cola

import torchvision
from transformers import AutoConfig, AutoFeatureExtractor

from typing import Any, Callable, Optional
from collections import OrderedDict

import layers

def classifier_network(embed_dim, dropout, out_dim):
    return nn.Sequential(
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(embed_dim, out_dim)
    )

class WavLM_MyOwn1(nn.Module):
    def __init__(self, input_size, regress_hidden_dim, output_dim, **kwargs):
        super(WavLM_MyOwn1, self).__init__()

        config = AutoConfig.from_pretrained("microsoft/wavlm-large")
        self.feature_extractor = layers.WavLMFeatureEncoder(config)
        self.feature_projection = layers.WavLMFeatureProjection(config)

        embed_dim=1024
        num_heads=8
        dropout=0.1

        self.attention = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=dropout,
            activation='relu',
            batch_first=True  # [B, T, E]
        )
        self.encoder = nn.TransformerEncoder(self.attention, num_layers=1)
        self.pooling = nn.AdaptiveAvgPool1d(1)  # or use mean over time dimension
        self.dse_cls = classifier_network(embed_dim, 0.1, output_dim)

    def forward(self, x):
        extract_features = self.feature_extractor(x)
        extract_features = extract_features.transpose(1, 2)
        hidden_states, extract_features = self.feature_projection(extract_features) # B, T, D

        hidden_states = self.encoder(hidden_states)  # Self-attention over time → same shape [64, 74, 1024]
        hidden_states = hidden_states.transpose(1, 2)  # [64, 1024, 74] for pooling over time
        hidden_states = self.pooling(hidden_states).squeeze(-1)  # [64, 1024]
        
        output = self.dse_cls(hidden_states)
        return output


class Opera_MyOwn1(nn.Module):
    def __init__(self, input_size, regress_hidden_dim, output_dim, **kwargs):
        super(Opera_MyOwn1, self).__init__()

        dim = 1280
        ckpt = torch.load("/run/media/viblab/Markov2/Pras/Thesis2/cough_wav_detect/pretrain_models/encoder-operaCE.ckpt")
        opera_model = Cola(encoder="efficientnet")
        opera_model.load_state_dict(ckpt["state_dict"], strict=False)

        embed_dim=1024
        num_heads=8
        dropout=0.1

        self.attention = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=dropout,
            activation='relu',
            batch_first=True  # [B, T, E]
        )
        self.encoder = nn.TransformerEncoder(self.attention, num_layers=1)
        self.pooling = nn.AdaptiveAvgPool1d(1)  # or use mean over time dimension
        self.dse_cls = classifier_network(embed_dim, 0.1, output_dim)

    def forward(self, x):
        extract_features = self.feature_extractor(x)
        extract_features = extract_features.transpose(1, 2)
        hidden_states, extract_features = self.feature_projection(extract_features) # B, T, D

        hidden_states = self.encoder(hidden_states)  # Self-attention over time → same shape [64, 74, 1024]
        hidden_states = hidden_states.transpose(1, 2)  # [64, 1024, 74] for pooling over time
        hidden_states = self.pooling(hidden_states).squeeze(-1)  # [64, 1024]
        
        output = self.dse_cls(hidden_states)
        return output