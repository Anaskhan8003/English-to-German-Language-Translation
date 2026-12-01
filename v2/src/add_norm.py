
import torch
import torch.nn as nn


class AddNorm(nn.Module):

    def __init__(self, d_model, dropout=0.1):
        super().__init__()

        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(d_model)

    def forward(self, x, sublayer_output):

        x = x + self.dropout(sublayer_output)

        return self.layer_norm(x)


if __name__ == "__main__":

    batch_size = 32
    sequence_length = 20
    d_model = 256

    add_norm = AddNorm(d_model=d_model)

    x = torch.randn(batch_size, sequence_length, d_model)
    sublayer_output = torch.randn(batch_size, sequence_length, d_model)

    output = add_norm(x, sublayer_output)

    print("Input shape:", x.shape)
    print("Sublayer output shape:", sublayer_output.shape)
    print("Final output shape:", output.shape)
