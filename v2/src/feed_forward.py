
import torch
import torch.nn as nn


class FeedForward(nn.Module):

    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model)
        )

    def forward(self, x):
        return self.network(x)


if __name__ == "__main__":

    batch_size = 32
    sequence_length = 20
    d_model = 256
    d_ff = 1024

    feed_forward = FeedForward(
        d_model=d_model,
        d_ff=d_ff
    )

    x = torch.randn(
        batch_size,
        sequence_length,
        d_model
    )

    output = feed_forward(x)

    print("Input shape:", x.shape)
    print("Output shape:", output.shape)
