import torch
from collections.abc import Callable, Iterable
from typing import Optional
import torch
import math
import pickle

def cross_entropy(logits, targets):
    # logits: B*S*V targets: B*S
    m = torch.amax(logits, dim=-1) # B*S
    logits_targets = logits.gather(-1,targets.unsqueeze(dim=-1)).squeeze(dim=-1) # B*S
    exp_sum = torch.exp(logits - m.unsqueeze(-1)).sum(-1) # B*S
    log_exp_sum = torch.log(exp_sum) # B*S
    lop_p = logits_targets - m - log_exp_sum
    return -lop_p.mean()

def learning_rate_schedule(t, lr_max, lr_min, T_warm, T_cos, **kwargs):
    if t<T_warm:
        lr = t / T_warm * lr_max
    elif T_warm<=t and t <= T_cos:
        lr = lr_min + 0.5*(1 + math.cos((t-T_warm) / (T_cos - T_warm)*math.pi))*(lr_max - lr_min)
    else:
        lr = lr_min
    return lr

def gradient_clipping(params, max_norm, eps=1e-6):
    if not isinstance(params, list):
        params = list(params)
    sum_of_square = 0
    for p in params:
        if p.grad is None:
            continue
        g = p.grad.data
        grad_norm = torch.norm(g)
        sum_of_square += grad_norm**2
    norm = math.sqrt(sum_of_square)
    if norm > max_norm:
        for p in params:
            if p.grad is None:
                continue
            g = p.grad.data
            p.grad.data = g / (norm + eps) * max_norm
    return norm
    
def save_checkpoint(model, optimizer, iteration, out):
    model_weight = model.state_dict()
    optim_weight = optimizer.state_dict()
    checkpoint = {}
    checkpoint["model"] = model_weight
    checkpoint['optim'] = optim_weight
    checkpoint['iter'] = iteration
    with open(out, 'wb') as f:
        pickle.dump(checkpoint, f)

def load_checkpoint(src, model, optimizer):
    with open(src, "rb") as f:
        states = pickle.load(f)
    model_weight = states["model"]
    optim_weight = states['optim']
    iteration = states['iter']
    model.load_state_dict(model_weight)
    optimizer.load_state_dict(optim_weight)
    return model, optimizer, iteration

class AdamW(torch.optim.Optimizer):
    def __init__(self, params, lr, weight_decay, betas, eps):
        defaults = {'lr':lr, 'betas':betas, 'weight_decay':weight_decay, 'eps':eps}
        super().__init__(params, defaults)

    def step(self, closure: Optional[Callable] = None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr = group["lr"] 
            beta1, beta2 = group["betas"]
            weight_decay = group["weight_decay"]
            eps = group['eps']
            for p in group['params']:
                if p.grad is None:
                    continue
                state = self.state[p]
                g = p.grad.data
                t = state.get('t',1)
                m = state.get('m',0) * beta1 + (1-beta1) * g
                v = state.get('v',0) * beta2 + (1-beta2) * g**2
                correction_item =  (1 - beta2**t)**0.5 / (1 - beta1**t)
                alpha_t = lr * correction_item
                p.data -= alpha_t * m / (v**0.5+eps) 
                p.data -= lr * weight_decay * p.data
                state['t'] = t + 1
                state['m'] = m
                state['v'] = v
        return loss

  
    
    
    