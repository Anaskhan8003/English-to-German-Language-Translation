
import torch
import torch.nn as nn

from encoder_layer import EncoderLayer


class TransformerEncoder(nn.Module):

    def __init__(
        self,
        num_layers,
        d_model,
        num_heads,
        d_ff,
        dropout=0.1
    ):
        super().__init__()

        self.layers = nn.ModuleList([
            EncoderLayer(
                d_model=d_model,
                num_heads=num_heads,
                d_ff=d_ff,
                dropout=dropout
            )
            for _ in range(num_layers)
        ])

    def forward(self, x, src_padding_mask=None):

        for layer in self.layers:
            x = layer(
                x,
                src_padding_mask=src_padding_mask
            )

        return x


if __name__ == "__main__":

    encoder = TransformerEncoder(
        num_layers=3,
        d_model=256,
        num_heads=4,
        d_ff=1024
    )

    x = torch.randn(32, 20, 256)

    padding_mask = torch.zeros(32, 20, dtype=torch.bool)
    padding_mask[:, -3:] = True

    output = encoder(
        x,
        src_padding_mask=padding_mask
    )

    print("Input shape:", x.shape)
    print("Encoder output shape:", output.shape)
    print("Encoder layers:", len(encoder.layers))
