import json
import torch
import random
import numpy as np
def train_data_loading(x, batch_size, context_length, device):
    input_ids = torch.empty(batch_size, context_length, device=device)
    labels = torch.empty(batch_size, context_length, device=device)
    for i in range(batch_size):
        s = random.randint(0, x.size-context_length-1)
        e = s + context_length 
        input_ids[i] = torch.tensor(x[s:e], device=device)
        labels[i] = torch.tensor(x[s+1:e+1], device=device)
    return input_ids.long(), labels.long()

def valid_data_loading(x, batch_size, context_length, offset, device):
    mini_batch_size = batch_size * context_length
    input_ids = torch.tensor(x[offset:offset+mini_batch_size],device=device).reshape(batch_size, context_length)
    labels = torch.tensor(x[offset+1:offset+mini_batch_size+1],device=device).reshape(batch_size, context_length)
    return input_ids.long(), labels.long()

def load_data_from_path(data_path, meta_path):
    with open(meta_path, "r", encoding="utf-8") as f:
        meta_data = json.load(f)
    return np.memmap(data_path,mode="r",dtype=meta_data['dtype'],shape=tuple(meta_data['shape']))


