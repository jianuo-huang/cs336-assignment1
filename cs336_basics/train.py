from dataclasses import dataclass
from cs336_basics.transformer import TransformerLM
from cs336_basics.train_utils import AdamW, cross_entropy, save_checkpoint, load_checkpoint, learning_rate_schedule
from cs336_basics.data import train_data_loading, valid_data_loading,load_data_from_path
import numpy as np
import numpy.typing as npt
import torch.nn.functional as F
import yaml
import wandb
import torch
import os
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

def train(train_data: npt.NDArray, valid_data: npt.NDArray, 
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
    context_len = train_config['context_length']

    model = TransformerLM(**model_config).to(device)
    optimizer = AdamW(model.parameters(), **optim_config)

    start_iteration = 0
    if system_config['resume']:
        resume_path = system_config['resume_path']
        if os.path.exists(resume_path):
            print(f"Loading checkpoint from {resume_path}")
            model, optimizer, iteration = load_checkpoint(resume_path, model, optimizer)
            print(f"Loaded checkpoint at iteration {iteration}")
            start_iteration = iteration + 1
    
    model.train()
    for i in range(start_iteration, start_iteration+iters):
        if lr_scheduler_config['type'] != 'constant':
            lr = learning_rate_schedule(i, **lr_scheduler_config)
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr
            
        optimizer.zero_grad()
        input_ids, labels = train_data_loading(train_data, bs, context_len, device)
        logits = model(input_ids) # B S vocab_size
        loss = cross_entropy(logits, labels)
        loss.backward()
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
                    },
                    step=i
                    )
                else:
                    print(f"{i}\{iters}", ": ", "train:", train_loss)
            if i % eval_interval == 0:
                valid_loss = valid(model,valid_data, valid_config['batch_size'], valid_config['context_length'],device=device)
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
def valid(model,x,batch_size,context_length,device):
    model.eval()
    total_loss = 0
    offset = 0
    full_size = len(x)-1 
    while True:
        left_size = full_size - offset
        left_batch = left_size // context_length
        if left_batch == 0:
            break
        elif left_batch < batch_size:
            batch_size = left_batch
        input_ids, labels= valid_data_loading(x, batch_size, context_length, offset, device)
        logits = model(input_ids)
        total_loss+=cross_entropy(logits, labels).item() * batch_size * context_length
        offset+=batch_size*context_length
    model.train()
    return (total_loss / offset)
        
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
    train_data = load_data_from_path(train_config['data_path'], train_config['meta_path'])
    valid_data = load_data_from_path(valid_config['data_path'], valid_config['meta_path'])
    train(torch.from_numpy(train_data), valid_data, config, model_config, optim_config, train_config, valid_config, lr_scheduler_config, system_config=system_config)

if __name__ == "__main__":
    main("/home/huangjianuo-20250903/assignment1-basics/cs336_basics/train.yaml")




        