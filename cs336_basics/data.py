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
    input_ids = torch.tensor(x[offset:offset+mini_batch_size]).reshape(batch_size, context_length)
    labels = torch.tensor(x[offset+1:offset+mini_batch_size+1]).reshape(batch_size, context_length)
    return input_ids.to(device, dtype=torch.long, non_blocking=True), labels.to(device, dtype=torch.long, non_blocking=True)

def load_data_from_path(data_path, meta_path):
    with open(meta_path, "r", encoding="utf-8") as f:
        meta_data = json.load(f)
    return np.memmap(data_path,mode="c",dtype=meta_data['dtype'],shape=tuple(meta_data['shape']))


class MyDataset(torch.utils.data.Dataset): 
    def __init__(self, data_path, meta_path, context_length):
        super().__init__()
        self.data = load_data_from_path(data_path, meta_path) 
        self.context_length = context_length

    def __len__(self):
        return (len(self.data) - 1) // self.context_length

    def __getitem__(self, block_idx):
        idx = block_idx * self.context_length
        chunk = self.data[idx : idx + self.context_length + 1]
        chunk = torch.from_numpy(chunk.astype(np.int64))
        input_ids = chunk[:-1]
        labels = chunk[1:]
        return input_ids, labels
