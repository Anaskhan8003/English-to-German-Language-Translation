
import torch
import torch.nn as nn

from multi_head_attention import MultiHeadAttention
from feed_forward import FeedForward
from add_norm import AddNorm


class EncoderLayer(nn.Module):

    def __init__(
        self,
        d_model,
        num_heads,
        d_ff,
        dropout=0.1
    ):
        super().__init__()

        self.self_attention = MultiHeadAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout
        )

        self.attention_norm = AddNorm(
            d_model=d_model,
            dropout=dropout
        )

        self.feed_forward = FeedForward(
            d_model=d_model,
            d_ff=d_ff,
            dropout=dropout
        )

        self.ffn_norm = AddNorm(
            d_model=d_model,
            dropout=dropout
        )

    def forward(self, x, src_padding_mask=None):

        attention_output, _ = self.self_attention(
            query=x,
            key=x,
            value=x,
            key_padding_mask=src_padding_mask,
            query_padding_mask=src_padding_mask
        )

        x = self.attention_norm(x, attention_output)

        ffn_output = self.feed_forward(x)

        x = self.ffn_norm(x, ffn_output)

        return x


if __name__ == "__main__":

    batch_size = 32
    sequence_length = 20
    d_model = 256

    encoder_layer = EncoderLayer(
        d_model=d_model,
        num_heads=4,
        d_ff=1024
    )

    x = torch.randn(
        batch_size,
        sequence_length,
        d_model
    )

    padding_mask = torch.zeros(
        batch_size,
        sequence_length,
        dtype=torch.bool
    )

    padding_mask[:, -3:] = True

    output = encoder_layer(
        x,
        src_padding_mask=padding_mask
    )

    print("Input shape:", x.shape)
    print("Encoder output shape:", output.shape)
