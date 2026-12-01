"""Cosine lookup over a supplied embedding table."""

import torch
import torch.nn.functional as F


def vq_cos_sim(embedding, input_tensor, use_dynamic_p=False,ddp=False):

    if ddp:
        embedding_weight = embedding.module.weight
    else:
        embedding_weight = embedding.weight


    input_norm = F.normalize(input_tensor, p=2, dim=2)
    embedding_norm = F.normalize(embedding_weight, p=2, dim=1)

    similarity = torch.matmul(input_norm, embedding_norm.t())
    cos_sim_values, indices = similarity.max(dim=2)

    if use_dynamic_p:

        return indices.squeeze(), cos_sim_values.squeeze()

    return indices.squeeze()
