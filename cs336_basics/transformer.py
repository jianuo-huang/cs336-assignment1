import math
import torch
import torch.nn as nn

def softmax(x: torch.Tensor, dim:int) -> torch.Tensor:
    m = torch.amax(x, dim=dim, keepdim=True)
    in_dtype = x.dtype
    x.to(torch.float32)
    x = x - m
    exp_x = torch.exp(x)
    ratio = 1 / torch.sum(exp_x, dim=dim, keepdim=True)
    return (exp_x * ratio).to(in_dtype)

def silu(x: torch.Tensor):
    return x * torch.sigmoid(x)

def relu(x: torch.Tensor):
    return x.clamp(min=0)

def scaled_dot_product_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    param q, k: b, ..., s, d_k
    param v: b, ..., s, d_v
    param mask: s,s
    """
    min_value = torch.finfo(torch.float32).min
    scale = 1 / q.shape[-1]**0.5
    attn_score = torch.einsum('b ... i d, b ... j d-> b ... i j', q, k) * scale
    attn_score = attn_score.masked_fill(~mask,min_value)
    attn_score = softmax(attn_score, dim=-1)
    attn_out = attn_score@v
    return attn_out
    
class Linear(nn.Module):
    def __init__(self, in_features, out_features, dtype=None):
        super().__init__()
        std = math.sqrt(2.0 / (in_features + out_features))
        self.weight = nn.Parameter(torch.empty(out_features,in_features,dtype=dtype))
        nn.init.trunc_normal_(self.weight, mean=0., std=std, a=-3*std, b=3*std)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x@self.weight.T

class Embedding(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, dtype=None):
        super().__init__()
        self.embedding = nn.Parameter(torch.empty(num_embeddings, embedding_dim, dtype=dtype))
        nn.init.trunc_normal_(self.embedding, mean=0., std=1, a=-3, b=3)
    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """
        token_ids, B S, long
        embedding, V D
        将token_ids中的每个token转成对应的embedding，得到最终的embedding: B S D
        """
        V,D = self.embedding.shape
        B,S = token_ids.shape
        token_ids = token_ids.unsqueeze(-1).expand(-1,-1,D)
        embedding = self.embedding.unsqueeze(0).expand(B,-1,-1)
        return embedding.gather(dim=1, index=token_ids)

class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5, dtype=None):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(d_model, dtype=dtype))
        self.eps = eps
        self.d_model = d_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x, B S D
        """
        in_dtype = x.dtype
        x = x.to(torch.float32)
        rms = torch.rsqrt(((x ** 2).sum(dim=-1) / self.d_model + self.eps)) ## B S
        result = torch.einsum('bsd,bs,d->bsd',x,rms,self.gamma) 
        return result.to(in_dtype)

class SwiGlu(nn.Module):
    def __init__(self, d_in: int, d_ff: int, dtype=None):
        super().__init__()
        self.up1 = Linear(d_in, d_ff, dtype)
        self.up2 = Linear(d_in, d_ff, dtype)
        self.down = Linear(d_ff, d_in, dtype)
   
    def forward(self, x: torch.Tensor):
        x_up1 = self.up1(x)
        x_up2 = self.up2(x)
        return self.down(silu(x_up1) * x_up2)

class Silu(nn.Module):
    def __init__(self, d_in: int, d_ff: int, dtype=None):
        super().__init__()
        self.up = Linear(d_in, d_ff, dtype)
        self.down = Linear(d_ff, d_in, dtype)
   
    def forward(self, x: torch.Tensor):
        x_up = self.up(x)
        return self.down(silu(x_up))

        
class RotaryPositionalEmbedding(nn.Module):
    def __init__(self, theta: float, d_k: int, max_seq_len: int):
        super().__init__()
        half = d_k // 2
        exponents = torch.arange(half)  / half
        freqs = 1 / theta ** exponents
        positions = torch.arange(max_seq_len) 
        angle_matrix = torch.einsum('s,d -> s d', positions, freqs)
        sin, cos = torch.sin(angle_matrix).repeat_interleave(2,dim=-1), torch.cos(angle_matrix).repeat_interleave(2,dim=-1)
        self.register_buffer("sin_emb", sin,  persistent=False)
        self.register_buffer("cos_emb", cos,  persistent=False)
         
    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        ## x: [... S D] token_positions: [... S]
        if token_positions is not None:
            sin = self.sin_emb[token_positions]
            cos = self.cos_emb[token_positions]
            sin = sin.unsqueeze(1)  
            cos = cos.unsqueeze(1)
        else:
            sin = self.sin_emb[:x.shape[-2], :]
            cos = self.cos_emb[:x.shape[-2], :]
        x1, x2 = x[..., 0::2], x[..., 1::2]
        x_rot = torch.stack((-x2, x1), dim=-1).flatten(-2)
        return x * cos + x_rot * sin

class MHA(nn.Module):
    def __init__(self, d_model: int, num_heads: int, use_rope: bool=False, theta: int=0, max_seq_len: int=0, elementwise_gate: bool=False, headwise_gate: bool=False):
        super().__init__()
        self.num_heads = num_heads
        self.d_head = d_model // num_heads
        self.use_rope = use_rope
        self.qkv_proj = Linear(d_model, d_model*3)
        self.out_proj = Linear(d_model, d_model)
        self.elementwise_gate = elementwise_gate
        self.headwise_gate = headwise_gate
        if elementwise_gate:
            self.attn_gate = Linear(d_model, d_model)
        elif headwise_gate:
            self.attn_gate = Linear(d_model, num_heads)
        if use_rope:
            self.rope = RotaryPositionalEmbedding(theta, self.d_head, max_seq_len)
        
        mask = torch.tril(torch.ones(max_seq_len, max_seq_len))
        mask = mask.bool()
        mask = mask.view(1, 1, max_seq_len, max_seq_len)
        self.register_buffer("causal_mask", mask, persistent=False)
        
    def forward(self, x: torch.Tensor, token_positions: torch.Tensor=None):
        qkv = self.qkv_proj(x)
        q,k,v = qkv.chunk(3,dim=-1)
        num_heads, d_head = self.num_heads, self.d_head
        bs, seq_len, d_model = q.shape[0], q.shape[1], q.shape[2]
        # split qkv to multi-head 
        q = q.reshape(bs,seq_len, self.num_heads, d_head).transpose(1,2).contiguous() # B S D -> B S n_head d_k -> B n_head S d_k
        k = k.reshape(bs,seq_len, self.num_heads, d_head).transpose(1,2).contiguous() # B S D -> B S n_head d_k -> B n_head S d_k
        v = v.reshape(bs,seq_len, self.num_heads, d_head).transpose(1,2).contiguous() # B S D -> B S n_head d_k -> B n_head S d_k
        # apply rope
        if self.use_rope:
            q = self.rope(q,token_positions)
            k = self.rope(k,token_positions)
        mask = self.causal_mask[:, :, :seq_len, :seq_len]
        if self.elementwise_gate:
            gate_score = self.attn_gate(x).reshape(bs,seq_len, self.num_heads, d_head).transpose(1,2).contiguous() # B S D -> B n_head S d_head
            gate_score = torch.sigmoid(gate_score)
        elif self.headwise_gate:
            gate_score = self.attn_gate(x).reshape(bs,seq_len, self.num_heads).transpose(1,2).contiguous() # B S D -> B n_head S
            gate_score = torch.sigmoid(gate_score).unsqueeze(-1).expand(-1,-1,-1,d_head) # B n_head S -> B n_head S d_head
        # B n_head s h_dim -> B s n_head h_dim -> B s n_head*h_dim
        attn_out = scaled_dot_product_attention(q,k,v,mask)
        if self.elementwise_gate or self.headwise_gate:
            attn_out = attn_out * gate_score
        attn_out = attn_out.transpose(1,2).contiguous().view(bs, seq_len, num_heads*d_head)
        return self.out_proj(attn_out)

class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, theta: int, max_seq_len: int, use_rope: bool=True,use_norm: bool=True, pre_norm: bool=True, ffn_type:str="swiglu", elementwise_gate: bool=False, headwise_gate: bool=False):
        super().__init__()
        if use_norm:
            self.norm1 = RMSNorm(d_model)
            self.norm2 = RMSNorm(d_model)
        else:
            self.norm1 = nn.Identity()
            self.norm2 = nn.Identity()
        self.pre_norm = pre_norm
        self.mha = MHA(d_model, num_heads, use_rope=use_rope, theta=theta, max_seq_len=max_seq_len, elementwise_gate=elementwise_gate, headwise_gate=headwise_gate)
        if ffn_type == "swiglu":
            self.ffn = SwiGlu(d_model, d_ff) 
        elif ffn_type == "silu":
            self.ffn = Silu(d_model, d_ff)
    def forward(self,x):
        token_positions = None
        if self.pre_norm:
            attn_out = self.mha(self.norm1(x),token_positions)
            x = x + attn_out
            ffn_out = self.ffn(self.norm2(x))
            return x + ffn_out
        else:
            attn_out = self.mha(x,token_positions)
            x = self.norm1(x + attn_out)
            ffn_out = self.ffn(x)
            return self.norm2(x + ffn_out)

class TransformerLM(nn.Module):
    def __init__(self, vocab_size: int, context_length: int, theta: int, num_layers: int, d_model: int, d_ff: int, num_heads: int, use_rope:bool=True,use_norm: bool=True, pre_norm: bool=True, ffn_type: str="swiglu", elementwise_gate: bool=False, headwise_gate: bool=False):
        super().__init__()
        self.embedding = Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList(
            [TransformerBlock(d_model, num_heads, d_ff,  theta, context_length, use_rope=use_rope,use_norm=use_norm, pre_norm=pre_norm, ffn_type=ffn_type, elementwise_gate=elementwise_gate, headwise_gate=headwise_gate) for i in range(num_layers)]
        ) 
        if use_norm and pre_norm:
            self.norm = RMSNorm(d_model)
        else:
            self.norm = nn.Identity()
        self.vocab_proj = Linear(d_model, vocab_size)
        print(self.count_parameters() / 1024 / 1024, "M parameters")
    def forward(self, input_ids):
        x = self.embedding(input_ids)
        for block in self.layers:
            x = block(x)
        out = self.vocab_proj(self.norm(x))
        return out
    def generate(self, input_ids, max_new_tokens, end_token_id=None):
        x = input_ids
        for step in range(max_new_tokens):
            logits = self(x)
            probs = softmax(logits[:, -1, :], dim=-1)
            next_token = torch.argmax(probs, dim=-1, keepdim=True)
            x = torch.cat([x, next_token], dim=-1)
            if next_token == end_token_id:
                break
        return x
    def count_parameters(self):
        return sum(p.numel() for p in self.parameters())
    
if __name__ == "__main__":
    model_config = {
        "vocab_size": 10000,
        "context_length": 256,
        "theta": 10000,
        "num_layers": 12,
        "num_heads": 12,
        "d_model": 768,
        "d_ff": 2048,
        "use_norm": True,
        "pre_norm": True,
        "use_rope": True,
        "ffn_type": "swiglu",
        "elementwise_gate": False,
        "headwise_gate": True
    }
    model = TransformerLM(**model_config)
    print(model.count_parameters() / 1024 / 1024)
    
        
        
        
        
        
        
        
        
         
    
        

        
        
        