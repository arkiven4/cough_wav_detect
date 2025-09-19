import pytorch_lightning as pl
import torch
from efficientnet_pytorch import EfficientNet
from torch.nn import functional as F
import numpy as np
from .htsat.htsat import HTSATWrapper
import random 


class Encoder(torch.nn.Module):
    def __init__(self, drop_connect_rate=0.1):
        super(Encoder, self).__init__()

        self.cnn1 = torch.nn.Conv2d(1, 3, kernel_size=3)
        self.efficientnet = EfficientNet.from_name(
            "efficientnet-b0", include_top=False, drop_connect_rate=drop_connect_rate
        )

    def forward(self, x):
        x = x.unsqueeze(1)

        x = self.cnn1(x)
        x = self.efficientnet(x)

        y = x.squeeze(3).squeeze(2)

        return y


class EncoderHTSAT(torch.nn.Module):
    def __init__(self, drop_connect_rate=0.1):
        super(EncoderHTSAT, self).__init__()
        self.encoder = HTSATWrapper()
        self.out_emb = 768
        
    def forward(self, x):
        x = x.unsqueeze(1)
        y = self.encoder(x)

        return y


class Cola(pl.LightningModule):
    def __init__(self, p=0.1, dim_fea=1280, dim_hidden=1280, dim_out=512, encoder="efficientnet", max_len=251, out_emb=2048):
        super().__init__()
        self.save_hyperparameters()

        self.p = p
        self.dim_fea, self.dim_hidden, self.dim_out = dim_fea, dim_hidden, dim_out
        self.do = torch.nn.Dropout(p=self.p)
        self.input_length = max_len

        self.encoder = Encoder(drop_connect_rate=p)
        self.encoder_model = encoder

        self.middle_enabled = (self.dim_fea != self.dim_hidden)
        if self.middle_enabled:
            self.middle = torch.nn.Linear(self.dim_fea, self.dim_hidden)

        self.g = torch.nn.Linear(self.dim_hidden, self.dim_out)
        self.layer_norm = torch.nn.LayerNorm(normalized_shape=self.dim_out)
        self.linear = torch.nn.Linear(self.dim_out, self.dim_out, bias=False)

    def forward(self, x):
        # print(x)
        x1, x2 = x

        if self.middle_enabled:
            x1 = self.do(self.middle(self.encoder(x1)))
        else:
            x1 = self.do(self.encoder(x1))
        x1 = self.do(self.g(x1))
        x1 = self.do(torch.tanh(self.layer_norm(x1)))

        if self.middle_enabled:
            x2 = self.do(self.middle(self.encoder(x2)))
        else:
            x2 = self.do(self.encoder(x2))
        x2 = self.do(self.g(x2))
        x2 = self.do(torch.tanh(self.layer_norm(x2)))

        x1 = self.linear(x1)

        return x1, x2

    def extract_feature(self, x, dim=1280):
        if self.encoder_model == "vit":
            return self.extract_feature_vit(x, dim)
        x = self.encoder(x)
        if dim == self.dim_fea:
            return x
        if self.middle_enabled:
            x = self.middle(x)
        if dim == self.dim_hidden:
            return x
        x = self.g(x)
        if dim == self.dim_out:
            return x
        raise NotImplementedError

    def test_step(self, x, batch_idx):
        x1, x2 = self(x)

        y = torch.arange(x1.size(0), device=x1.device)

        y_hat = torch.mm(x1, x2.t())

        loss = F.cross_entropy(y_hat, y)

        _, predicted = torch.max(y_hat, 1)
        acc = (predicted == y).double().mean()

        self.log("test_loss", loss)
        self.log("test_acc", acc)