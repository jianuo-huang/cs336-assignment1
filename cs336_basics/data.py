import json
import torch
import random
import numpy as np
def train_data_loading(x, batch_size, context_length, device):
    input_ids = []
    labels = []
    if not isinstance(x, torch.Tensor):
        x = torch.from_numpy(x)
    for i in range(batch_size):
        s = random.randint(0, x.shape[0]-context_length-1)
        e = s + context_length 
        input_ids.append(x[s:e])
        labels.append(x[s+1:e+1])
    input_ids = torch.stack(input_ids, dim=0).to(device, dtype=torch.long, non_blocking=True)
    labels = torch.stack(labels, dim=0).to(device, dtype=torch.long, non_blocking=True)
    return input_ids, labels

def valid_data_loading(x, batch_size, context_length, offset, device):
    mini_batch_size = batch_size * context_length
    input_ids = torch.tensor(x[offset:offset+mini_batch_size],device=device).reshape(batch_size, context_length)
    labels = torch.tensor(x[offset+1:offset+mini_batch_size+1],device=device).reshape(batch_size, context_length)
    return input_ids.long(), labels.long()

def load_data_from_path(data_path, meta_path):
    with open(meta_path, "c", encoding="utf-8") as f:
        meta_data = json.load(f)
    return np.memmap(data_path,mode="r",dtype=meta_data['dtype'],shape=tuple(meta_data['shape']))


