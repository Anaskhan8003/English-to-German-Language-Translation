
import torch
import torch.nn as nn

from multi_head_attention import MultiHeadAttention
from feed_forward import FeedForward
from add_norm import AddNorm


class DecoderLayer(nn.Module):

    def __init__(
        self,
        d_model,
        num_heads,
        d_ff,
        dropout=0.1
    ):
        super().__init__()

        # Masked self-attention
        self.self_attention = MultiHeadAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout
        )

        self.self_attention_norm = AddNorm(
            d_model=d_model,
            dropout=dropout
        )

        # Cross-attention
        self.cross_attention = MultiHeadAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout
        )

        self.cross_attention_norm = AddNorm(
            d_model=d_model,
            dropout=dropout
        )

        # Feed-forward network
        self.feed_forward = FeedForward(
            d_model=d_model,
            d_ff=d_ff,
            dropout=dropout
        )

        self.ffn_norm = AddNorm(
            d_model=d_model,
            dropout=dropout
        )

    def forward(
        self,
        x,
        encoder_output,
        tgt_padding_mask=None,
        src_padding_mask=None
    ):

        # Masked self-attention
        attention_output, _ = self.self_attention(
            query=x,
            key=x,
            value=x,
            key_padding_mask=tgt_padding_mask,
            query_padding_mask=tgt_padding_mask,
            causal_mask=True
        )

        x = self.self_attention_norm(
            x,
            attention_output
        )

        # Cross-attention
        attention_output, _ = self.cross_attention(
            query=x,
            key=encoder_output,
            value=encoder_output,
            key_padding_mask=src_padding_mask,
            query_padding_mask=tgt_padding_mask
        )

        x = self.cross_attention_norm(
            x,
            attention_output
        )

        # Feed-forward
        ffn_output = self.feed_forward(x)

        x = self.ffn_norm(x, ffn_output)

        return x


if __name__ == "__main__":

    batch_size = 32
    target_length = 20
    source_length = 25
    d_model = 256

    decoder_layer = DecoderLayer(
        d_model=d_model,
        num_heads=4,
        d_ff=1024
    )

    decoder_input = torch.randn(
        batch_size,
        target_length,
        d_model
    )

    encoder_output = torch.randn(
        batch_size,
        source_length,
        d_model
    )

    tgt_padding_mask = torch.zeros(
        batch_size,
        target_length,
        dtype=torch.bool
    )

    src_padding_mask = torch.zeros(
        batch_size,
        source_length,
        dtype=torch.bool
    )

    tgt_padding_mask[:, -3:] = True
    src_padding_mask[:, -3:] = True

    output = decoder_layer(
        x=decoder_input,
        encoder_output=encoder_output,
        tgt_padding_mask=tgt_padding_mask,
        src_padding_mask=src_padding_mask
    )

    print("Decoder input:", decoder_input.shape)
    print("Encoder output:", encoder_output.shape)
    print("Decoder output:", output.shape)
