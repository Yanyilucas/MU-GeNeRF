import torch
from torch.optim import SGD, Adam, AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR


def get_optimizer_param(type, param_group):
    eps = 1e-8
    if type == "sgd":
        optimizer = SGD(param_group)
    elif type == "adam":
        optimizer = Adam(param_group, eps=eps)
    elif type == "adamw":
        optimizer = AdamW(param_group)
    else:
        raise ValueError("optimizer not recognized!")
    return optimizer

def get_scheduler(type, lr, lr_end, max_step, optimizer):
    eps = 1e-8
    if type == "cosine":
        scheduler = CosineAnnealingLR(optimizer, T_max=max_step, eta_min=eps)
    else:
        scheduler_module = getattr(torch.optim.lr_scheduler, type)
        if lr_end:
            assert type == "ExponentialLR"
            gamma = (lr_end / lr) ** (1.0 / max_step)
        scheduler = scheduler_module(optimizer, gamma=gamma)
    return scheduler


def get_learning_rate(optimizer):
    for param_group in optimizer.param_groups:
        return param_group["lr"]
