# models/transformer/transformer.py

import torch
import torch.nn as nn

class SimpleTransformer(nn.Module):

    def __init__(
        self,
        vocab_size,
        embed_dim,
        num_heads,
        hidden_dim
    ):

        super(SimpleTransformer, self).__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            embed_dim
        )

        self.attention = nn.MultiheadAttention(
            embed_dim,
            num_heads
        )

        self.fc = nn.Linear(
            embed_dim,
            hidden_dim
        )

    def forward(self, x):

        x = self.embedding(x)

        x, _ = self.attention(
            x,
            x,
            x
        )

        x = self.fc(x)

        return x