
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadAttention(nn.Module):

    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()

        assert d_model % num_heads == 0, (
            "d_model must be divisible by num_heads"
        )

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)

        self.w_o = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout)


    def forward(
        self,
        query,
        key,
        value,
        key_padding_mask=None,
        query_padding_mask=None,
        causal_mask=False
    ):

        batch_size = query.size(0)
        query_length = query.size(1)
        key_length = key.size(1)

        Q = self.w_q(query)
        K = self.w_k(key)
        V = self.w_v(value)

        Q = Q.view(
            batch_size, query_length,
            self.num_heads, self.head_dim
        ).transpose(1, 2)

        K = K.view(
            batch_size, key_length,
            self.num_heads, self.head_dim
        ).transpose(1, 2)

        V = V.view(
            batch_size, key_length,
            self.num_heads, self.head_dim
        ).transpose(1, 2)

        scores = torch.matmul(
            Q, K.transpose(-2, -1)
        ) / (self.head_dim ** 0.5)

        if key_padding_mask is not None:
            scores = scores.masked_fill(
                key_padding_mask[:, None, None, :],
                float("-inf")
            )

        if causal_mask:
            mask = torch.triu(
                torch.ones(
                    query_length,
                    key_length,
                    device=query.device,
                    dtype=torch.bool
                ),
                diagonal=1
            )

            scores = scores.masked_fill(
                mask,
                float("-inf")
            )

        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)

        context = torch.matmul(attention_weights, V)

        context = context.transpose(1, 2).contiguous()

        context = context.view(
            batch_size, query_length, self.d_model
        )

        output = self.w_o(context)

        # Zero out padded query positions
        if query_padding_mask is not None:
            output = output.masked_fill(
                query_padding_mask.unsqueeze(-1),
                0.0
            )

        return output, attention_weights



if __name__ == "__main__":

    batch_size = 2
    sequence_length = 6
    d_model = 256
    num_heads = 4

    attention = MultiHeadAttention(
        d_model=d_model,
        num_heads=num_heads,
        dropout=0.0
    )

    x = torch.randn(batch_size, sequence_length, d_model)

    padding_mask = torch.tensor([
        [False, False, False, False, True, True],
        [False, False, False, True, True, True]
    ])

    output, weights = attention(
        query=x,
        key=x,
        value=x,
        key_padding_mask=padding_mask,
        query_padding_mask=padding_mask
    )

    padded_outputs = output[padding_mask]

    print("Output shape:", output.shape)
    print("Attention weights shape:", weights.shape)
    print("Padded outputs are zero:", torch.all(padded_outputs == 0).item())
    print("Maximum padded output:", padded_outputs.abs().max().item())
