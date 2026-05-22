# models/transformer/attention.py

import torch
import torch.nn.functional as F

def scaled_dot_product_attention(
    query,
    key,
    value
):

    d_k = query.size(-1)

    scores = torch.matmul(
        query,
        key.transpose(-2, -1)
    ) / torch.sqrt(torch.tensor(d_k).float())

    attention_weights = F.softmax(
        scores,
        dim=-1
    )

    output = torch.matmul(
        attention_weights,
        value
    )

    return output