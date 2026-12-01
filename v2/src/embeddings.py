
import torch
import torch.nn as nn


class TokenEmbedding(nn.Module):

    def __init__(self, vocab_size, d_model, padding_idx=0):
        super().__init__()

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=d_model,
            padding_idx=padding_idx
        )

    def forward(self, token_ids):
        return self.embedding(token_ids)


if __name__ == "__main__":

    vocab_size = 8000
    d_model = 256

    embedding = TokenEmbedding(vocab_size, d_model)

    token_ids = torch.tensor([
        [2, 145, 892, 342, 3, 0],
        [2, 451, 231, 3, 0, 0]
    ])

    output = embedding(token_ids)

    print("Input shape:", token_ids.shape)
    print("Embedding shape:", output.shape)
    print("Padding embedding:", output[0, 5])
