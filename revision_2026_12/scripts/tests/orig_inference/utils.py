import torch
def normalize_logweights(logw, dim=-1):
    return torch.softmax(logw, dim=dim)
def topk_per_batch(*a, **k): raise NotImplementedError
def stack_scores(*a, **k): raise NotImplementedError
