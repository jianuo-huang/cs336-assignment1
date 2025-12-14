from dataclasses import dataclass
from cs336_basics.transformer import TransformerLM
from cs336_basics.train_utils import AdamW, cross_entropy, save_checkpoint, load_checkpoint, learning_rate_schedule, gradient_clipping
from cs336_basics.data import  MyDataset
import numpy as np
import numpy.typing as npt
import torch.nn.functional as F
from torch.utils.data import DataLoader
import yaml
import wandb
import torch
import os
import random

# 模型配置
@dataclass
class ModelConfig:
    vocab_size: int = 10000
    context_length: int = 256
    theta: int = 10000
    num_layers: int = 4
    num_heads: int = 16
    d_model: int = 512
    d_ff: int = 1344

# 优化器配置
@dataclass
class OptimConfig:
    lr: float = 1e-3
    weight_decay: float = 0.01
    betas: float = (0.9, 0.95)
    eps: float = 1e-8

# 训练参数配置
#dataclass
class TrainConfig:
    iters: int
    batch_size: int
    context_length: int

def seed_everything(seed=42):
    # 1. Python 原生
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    # 2. NumPy (关键，DataLoader 若用到 numpy 会受此影响)
    np.random.seed(seed)
    # 3. PyTorch
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed) # 如果有多张卡
    print(f"🔒 Global seed set to {seed}")

def train(train_data: MyDataset, valid_data: MyDataset, 
          config: dict, model_config: ModelConfig, optim_config: OptimConfig, 
          train_config: TrainConfig, valid_config, lr_scheduler_config, system_config):
    
    use_wandb = system_config['use_wandb']
    if use_wandb:
        wandb.init(
            project=system_config['project_name'],
            name='test_wandb',
            config=config
        )

    device = system_config['device']
    interval = system_config['log_interval']
    eval_interval = system_config['eval_interval']
    save_interval = system_config['save_interval']
    iters = train_config['iters']
    bs = train_config['batch_size']

    model = TransformerLM(**model_config).to(device)
    model = torch.compile(model)
    optimizer = AdamW(model.parameters(), **optim_config)

    start_iteration = 0
    if system_config['resume']:
        resume_path = system_config['resume_path']
        if os.path.exists(resume_path):
            print(f"Loading checkpoint from {resume_path}")
            model, optimizer, iteration = load_checkpoint(resume_path, model, optimizer)
            print(f"Loaded checkpoint at iteration {iteration}")
            start_iteration = iteration + 1
    
    train_loader = DataLoader(train_data, batch_size=bs, shuffle=True, drop_last=True,num_workers=4)
    train_iter = iter(train_loader)
    valid_loader = DataLoader(valid_data, batch_size=valid_config['batch_size'], shuffle=False,num_workers=4)

    model.train()
    for i in range(start_iteration, start_iteration+iters):
        if lr_scheduler_config['type'] != 'constant':
            lr = learning_rate_schedule(i, **lr_scheduler_config)
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr
            
        optimizer.zero_grad()
        try:
            input_ids, labels = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            input_ids, labels = next(train_iter)
        input_ids = input_ids.to(device, dtype=torch.long, non_blocking=True)
        labels = labels.to(device, dtype=torch.long, non_blocking=True)

        logits = model(input_ids) # B S vocab_size
        loss = cross_entropy(logits, labels)
        loss.backward()
        grad_norm = 0.0
        if train_config['grad_clip'] is not None:
           grad_norm = gradient_clipping(model.parameters(), train_config['grad_clip'])
        optimizer.step()
        if i % save_interval == 0:
            out_path = os.path.join(system_config['out_dir'], f"step_{i}.pkl")
            save_checkpoint(model, optimizer, i, out=out_path)
        with torch.no_grad():
            if i % interval == 0:
                train_loss = loss.item()
                if use_wandb:
                    wandb.log({
                        "train/loss": train_loss,
                        "train/lr": optimizer.param_groups[0]['lr'],
                        "train/grad_norm": grad_norm,
                    },
                    step=i
                    )
                else:
                    print(f"{i}\{iters}", ": ", "train:", train_loss)
            if i and i % eval_interval == 0:
                valid_loss = valid(model,valid_loader,device=device)
                if use_wandb:
                    wandb.log({
                        "val/loss": valid_loss
                    },
                    step=i
                    )
                else:
                    print(f"{i}\{iters}", ": ", "valid:",valid_loss)
    if use_wandb:
        wandb.finish()

@torch.no_grad()
def valid(model,dataloader,device):
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for inputs, labels in dataloader:
        inputs = inputs.to(device, dtype=torch.long, non_blocking=True)
        labels = labels.to(device, dtype=torch.long, non_blocking=True)
        logits = model(inputs)
        loss = cross_entropy(logits, labels)
        num_tokens = inputs.numel()
        total_loss+=loss.item() * num_tokens
        total_tokens+=num_tokens
    model.train()
    return (total_loss / total_tokens)
        
def main(config_path):
    # 读入完整的配置
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    train_config = config['train']
    model_config = config['model']
    optim_config = config['optimizer']
    system_config = config['system']
    valid_config = config['valid']
    lr_scheduler_config = config['lr_scheduler']
    # 构造data
    seed_everything(system_config['seed'])
    train_data = MyDataset(train_config['data_path'], train_config['meta_path'], train_config['context_length'])
    valid_data = MyDataset(valid_config['data_path'], valid_config['meta_path'], valid_config['context_length'])
    train(train_data, valid_data, config, model_config, optim_config, train_config, valid_config, lr_scheduler_config, system_config=system_config)

if __name__ == "__main__":
    main("/home/huangjianuo-20250903/assignment1-basics/cs336_basics/train.yaml")




        