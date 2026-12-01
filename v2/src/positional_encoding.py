
import math

import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):

    def __init__(self, d_model, max_length=128, dropout=0.1):
        super().__init__()

        self.dropout = nn.Dropout(p=dropout)

        position = torch.arange(max_length).unsqueeze(1)

        div_term = torch.exp(
            torch.arange(0, d_model, 2) *
            (-math.log(10000.0) / d_model)
        )

        pe = torch.zeros(max_length, d_model)

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)

        self.register_buffer("pe", pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


if __name__ == "__main__":

    d_model = 256

    positional_encoding = PositionalEncoding(
        d_model=d_model,
        max_length=128
    )

    embeddings = torch.randn(2, 10, d_model)

    output = positional_encoding(embeddings)

    print("Input shape:", embeddings.shape)
    print("Output shape:", output.shape)
    print("Positional encoding shape:", positional_encoding.pe.shape)
