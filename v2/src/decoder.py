
import torch
import torch.nn as nn

from decoder_layer import DecoderLayer


class TransformerDecoder(nn.Module):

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
            DecoderLayer(
                d_model=d_model,
                num_heads=num_heads,
                d_ff=d_ff,
                dropout=dropout
            )
            for _ in range(num_layers)
        ])

    def forward(
        self,
        x,
        encoder_output,
        tgt_padding_mask=None,
        src_padding_mask=None
    ):

        for layer in self.layers:
            x = layer(
                x=x,
                encoder_output=encoder_output,
                tgt_padding_mask=tgt_padding_mask,
                src_padding_mask=src_padding_mask
            )

        return x


if __name__ == "__main__":

    decoder = TransformerDecoder(
        num_layers=3,
        d_model=256,
        num_heads=4,
        d_ff=1024
    )

    decoder_input = torch.randn(32, 20, 256)
    encoder_output = torch.randn(32, 25, 256)

    tgt_padding_mask = torch.zeros(32, 20, dtype=torch.bool)
    src_padding_mask = torch.zeros(32, 25, dtype=torch.bool)

    tgt_padding_mask[:, -3:] = True
    src_padding_mask[:, -3:] = True

    output = decoder(
        x=decoder_input,
        encoder_output=encoder_output,
        tgt_padding_mask=tgt_padding_mask,
        src_padding_mask=src_padding_mask
    )

    print("Decoder input:", decoder_input.shape)
    print("Encoder output:", encoder_output.shape)
    print("Decoder output:", output.shape)
    print("Decoder layers:", len(decoder.layers))
