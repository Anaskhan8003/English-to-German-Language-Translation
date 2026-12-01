
import math

import torch
import torch.nn as nn

from embeddings import TokenEmbedding
from positional_encoding import PositionalEncoding
from encoder import TransformerEncoder
from decoder import TransformerDecoder


class Transformer(nn.Module):

    def __init__(
        self,
        vocab_size,
        d_model=256,
        num_heads=4,
        num_encoder_layers=3,
        num_decoder_layers=3,
        d_ff=1024,
        max_length=128,
        dropout=0.1,
        padding_idx=0
    ):
        super().__init__()

        # Shared token embedding
        self.token_embedding = TokenEmbedding(
            vocab_size=vocab_size,
            d_model=d_model,
            padding_idx=padding_idx
        )

        # Positional encoding
        self.positional_encoding = PositionalEncoding(
            d_model=d_model,
            max_length=max_length,
            dropout=dropout
        )

        # Encoder
        self.encoder = TransformerEncoder(
            num_layers=num_encoder_layers,
            d_model=d_model,
            num_heads=num_heads,
            d_ff=d_ff,
            dropout=dropout
        )

        # Decoder
        self.decoder = TransformerDecoder(
            num_layers=num_decoder_layers,
            d_model=d_model,
            num_heads=num_heads,
            d_ff=d_ff,
            dropout=dropout
        )

        # Output projection
        self.output_projection = nn.Linear(
            d_model,
            vocab_size
        )

        self.d_model = d_model

    def forward(
        self,
        src_ids,
        decoder_input,
        src_padding_mask,
        decoder_padding_mask
    ):

        # Source embeddings
        src_embeddings = self.token_embedding(src_ids)

        src_embeddings = src_embeddings * math.sqrt(self.d_model)

        src_embeddings = self.positional_encoding(
            src_embeddings
        )

        # Encoder
        encoder_output = self.encoder(
            src_embeddings,
            src_padding_mask=src_padding_mask
        )

        # Target embeddings
        tgt_embeddings = self.token_embedding(decoder_input)

        tgt_embeddings = tgt_embeddings * math.sqrt(self.d_model)

        tgt_embeddings = self.positional_encoding(
            tgt_embeddings
        )

        # Decoder
        decoder_output = self.decoder(
            x=tgt_embeddings,
            encoder_output=encoder_output,
            tgt_padding_mask=decoder_padding_mask,
            src_padding_mask=src_padding_mask
        )

        # Vocabulary logits
        logits = self.output_projection(decoder_output)

        return logits


if __name__ == "__main__":

    vocab_size = 8000
    batch_size = 4
    src_length = 30
    tgt_length = 25

    model = Transformer(
        vocab_size=vocab_size,
        d_model=256,
        num_heads=4,
        num_encoder_layers=3,
        num_decoder_layers=3,
        d_ff=1024,
        max_length=128
    )

    src_ids = torch.randint(
        4, vocab_size,
        (batch_size, src_length)
    )

    decoder_input = torch.randint(
        4, vocab_size,
        (batch_size, tgt_length)
    )

    src_padding_mask = torch.zeros(
        batch_size, src_length,
        dtype=torch.bool
    )

    decoder_padding_mask = torch.zeros(
        batch_size, tgt_length,
        dtype=torch.bool
    )

    logits = model(
        src_ids=src_ids,
        decoder_input=decoder_input,
        src_padding_mask=src_padding_mask,
        decoder_padding_mask=decoder_padding_mask
    )

    print("Source shape:", src_ids.shape)
    print("Decoder input shape:", decoder_input.shape)
    print("Logits shape:", logits.shape)

    print(
        "Total parameters:",
        sum(p.numel() for p in model.parameters())
    )
