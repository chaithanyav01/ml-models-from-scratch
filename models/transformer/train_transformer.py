# models/transformer/train_transformer.py

import torch

from transformer import SimpleTransformer

model = SimpleTransformer(
    vocab_size=10000,
    embed_dim=128,
    num_heads=4,
    hidden_dim=256
)

dummy_input = torch.randint(
    0,
    10000,
    (32, 20)
)

output = model(dummy_input)

print(output.shape)