import torch.nn as nn
import torch.optim as optim

def get_loss_fn(loss_name):
    if loss_name == 'mse':
        return nn.MSELoss()
    elif loss_name == 'bce':
        return nn.BCELoss()
    else:
        raise ValueError(f"Loss {loss_name} not supported")

def get_optimizer(model, config):
    return optim.Adam(
        model.parameters(),
        lr=config['training']['lr'],
        weight_decay=config['training']['weight_decay']
    )

def get_scheduler(optimizer, config):
    name = config['training']['scheduler']
    if name == 'plateau':
        return optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=5, factor=0.5)
    elif name == 'step':
        return optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)
    elif name == 'cosine':
        return optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config['training']['epochs'], eta_min=0, last_epoch=-1)
    return None
