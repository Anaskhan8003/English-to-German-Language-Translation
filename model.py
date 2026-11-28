
import math
import torch
import torch.nn as nn


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, masked=False):
        super().__init__()

        assert d_model % n_heads == 0

        self.d_k = d_model // n_heads
        self.n_heads = n_heads
        self.masked = masked

        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)

    def forward(self, q, k, v, pad_mask=None):
        B, Tq, D = q.shape
        _, Tk, _ = k.shape
        _, Tv, _ = v.shape

        Q = self.W_q(q).view(
            B, Tq, self.n_heads, self.d_k
        ).transpose(1, 2)

        K = self.W_k(k).view(
            B, Tk, self.n_heads, self.d_k
        ).transpose(1, 2)

        V = self.W_v(v).view(
            B, Tv, self.n_heads, self.d_k
        ).transpose(1, 2)

        scores = torch.matmul(
            Q, K.transpose(-2, -1)
        ) / math.sqrt(self.d_k)

        if self.masked:
            causal = torch.tril(
                torch.ones(Tq, Tk, device=q.device)
            )
            scores = scores.masked_fill(
                causal == 0, float("-inf")
            )

        if pad_mask is not None:
            scores = scores.masked_fill(
                pad_mask == 0, float("-inf")
            )

        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, V)

        out = out.transpose(1, 2).contiguous().view(B, Tq, D)

        return self.W_o(out)


class EncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff):
        super().__init__()

        self.attn = MultiHeadAttention(d_model, n_heads)
        self.norm1 = nn.LayerNorm(d_model)

        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Linear(d_ff, d_model)
        )

        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x, src_mask):
        x = self.norm1(x + self.attn(x, x, x, src_mask))
        x = self.norm2(x + self.ffn(x))
        return x


class DecoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff):
        super().__init__()

        self.self_attn = MultiHeadAttention(
            d_model, n_heads, masked=True
        )

        self.cross_attn = MultiHeadAttention(d_model, n_heads)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Linear(d_ff, d_model)
        )

        self.norm3 = nn.LayerNorm(d_model)

    def forward(self, x, enc_out, src_mask, tgt_mask):
        x = self.norm1(
            x + self.self_attn(x, x, x, tgt_mask)
        )

        x = self.norm2(
            x + self.cross_attn(x, enc_out, enc_out, src_mask)
        )

        x = self.norm3(x + self.ffn(x))

        return x


class Transformer(nn.Module):
    def __init__(
        self,
        vocab_size,
        d_model=256,
        n_heads=4,
        n_layers=3,
        d_ff=512,
        max_len=512,
        pad_id=0
    ):
        super().__init__()

        self.pad_id = pad_id

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)

        self.encoders = nn.ModuleList([
            EncoderLayer(d_model, n_heads, d_ff)
            for _ in range(n_layers)
        ])

        self.decoders = nn.ModuleList([
            DecoderLayer(d_model, n_heads, d_ff)
            for _ in range(n_layers)
        ])

        self.fc_out = nn.Linear(d_model, vocab_size)

    def create_pad_mask(self, ids):
        return (ids != self.pad_id).unsqueeze(1).unsqueeze(2)

    def forward(self, src_ids, tgt_ids):
        B, S = src_ids.shape
        _, T = tgt_ids.shape

        src_mask = self.create_pad_mask(src_ids)
        tgt_mask = self.create_pad_mask(tgt_ids)

        src_pos = torch.arange(S, device=src_ids.device)
        tgt_pos = torch.arange(T, device=tgt_ids.device)

        src = self.tok_emb(src_ids) + self.pos_emb(src_pos)
        tgt = self.tok_emb(tgt_ids) + self.pos_emb(tgt_pos)

        for enc in self.encoders:
            src = enc(src, src_mask)

        for dec in self.decoders:
            tgt = dec(tgt, src, src_mask, tgt_mask)

        return self.fc_out(tgt)
