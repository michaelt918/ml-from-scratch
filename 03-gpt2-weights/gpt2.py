from dataclasses import dataclass
import torch
import torch.nn as nn
from torch.nn import functional as F
from transformers import GPT2Tokenizer
from transformers import GPT2LMHeadModel

@dataclass
class GPTConfig:
  block_size: int = 1024
  vocab_size: int = 50257 # 50k from 
  n_layer: int = 12
  n_head: int = 12
  n_embed: int = 768 # 64*12

class CausalSelfAttention(nn.Module):
  def __init__(self, config):
    super().__init__()
    # make sure that n_embed is a multiple of n_head
    assert config.n_embed % config.n_head == 0
    # make the key, query, value matrices all batched
    self.c_attn = nn.Linear(config.n_embed, 3 * config.n_embed)
    self.c_proj = nn.Linear(config.n_embed, config.n_embed) # out projection
    # store variables for access in forward
    self.n_embed = config.n_embed
    self.n_head = config.n_head
    # really a mask, not a bias, but following gpt2 naming convention
    self.register_buffer('bias', torch.tril(torch.ones([config.block_size, config.block_size]))
                                  .view(1, 1, config.block_size, config.block_size))
    
  def forward(self, x):
    B,T,C = x.shape
    kqv = self.c_attn(x) # (B,T,3*C)
    q, k, v = kqv.split(self.n_embed, dim=2) # 3 x (B,T,C)
    q = q.view(B,T, self.n_head, C // self.n_head).transpose(1,2) # (B, H, T, hs)
    k = k.view(B,T, self.n_head, C // self.n_head).transpose(1,2) # (B, H, T, hs)
    v = v.view(B,T, self.n_head, C // self.n_head).transpose(1,2) # (B, H, T, hs)
    att = (q @ k.transpose(-2, -1)) * k.shape[-1]**-0.5 # (B, H, T, hs) @ (B, H, hs, T) -> (B, H, T, T)
    att = att.masked_fill(self.bias[:,:,:T,:T] == 0, float('-inf'))
    att = F.softmax(att, dim=-1)
    y = att @ v # (B, H, T, T) @ (B, H, T, hs) -> (B, H, T, hs)
    # now reassemble head outputs side by side
    y = y.transpose(1,2).contiguous().view(B,T,C)
    # output projection
    y = self.c_proj(y)
    return y

class MLP(nn.Module):
  def __init__(self, config):
    super().__init__()
    self.c_fc = nn.Linear(config.n_embed, 4*config.n_embed)
    self.act = nn.GELU(approximate='tanh')
    self.c_proj = nn.Linear(4*config.n_embed, config.n_embed)

  def forward(self, x):
    x = self.c_fc(x)
    x = self.act(x)
    x = self.c_proj(x)
    return x

class Block(nn.Module):
  '''A transformer block'''
  def __init__(self, config):
    super().__init__()
    self.ln_1 = nn.LayerNorm(config.n_embed)
    self.attn = CausalSelfAttention(config)
    self.ln_2 = nn.LayerNorm(config.n_embed)
    self.mlp = MLP(config)

  def forward(self, x):
    x = x + self.attn(self.ln_1(x)) # residual connections
    x = x + self.mlp(self.ln_2(x)) # residual connections
    return x

class GPT(nn.Module):
  def __init__(self, config):
    super().__init__()
    self.config = config

    self.transformer = nn.ModuleDict(dict(
        wte = nn.Embedding(config.vocab_size, config.n_embed),
        wpe = nn.Embedding(config.block_size, config.n_embed),
        h = nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
        ln_f = nn.LayerNorm(config.n_embed)
    ))
    self.lm_head = nn.Linear(config.n_embed, config.vocab_size, bias=False)

  @classmethod
  def from_pretrained(cls, model_type):
    """Loads pretrained GPT-2 model weights from huggingface"""
    assert model_type in {'gpt2', 'gpt2-medium', 'gpt2-large', 'gpt2-xl'}
    from transformers import GPT2LMHeadModel
    print("loading weights from pretrained gpt: %s" % model_type)

    # n_layer, n_head and n_embd are determined from model_type
    config_args = {
        'gpt2':         dict(n_layer=12, n_head=12, n_embed=768),  # 124M params
        'gpt2-medium':  dict(n_layer=24, n_head=16, n_embed=1024), # 350M params
        'gpt2-large':   dict(n_layer=36, n_head=20, n_embed=1280), # 774M params
        'gpt2-xl':      dict(n_layer=48, n_head=25, n_embed=1600), # 1558M params
    }[model_type]
    config_args['vocab_size'] = 50257 # always 50257 for GPT model checkpoints
    config_args['block_size'] = 1024 # always 1024 for GPT model checkpoints
    # create a from-scratch initialized minGPT model
    config = GPTConfig(**config_args)
    model = GPT(config)
    sd = model.state_dict()
    sd_keys = sd.keys()
    sd_keys = [k for k in sd_keys if not k.endswith('.attn.bias')] # discard this mask / buffer, not a param

    # init a huggingface/transformers model
    model_hf = GPT2LMHeadModel.from_pretrained(model_type)
    sd_hf = model_hf.state_dict()

    # copy while ensuring all of the parameters are aligned and match in names and shapes
    sd_keys_hf = sd_hf.keys()
    sd_keys_hf = [k for k in sd_keys_hf if not k.endswith('.attn.masked_bias')] # ignore these, just a buffer
    sd_keys_hf = [k for k in sd_keys_hf if not k.endswith('.attn.bias')] # same, just the mask (buffer)
    transposed = ['attn.c_attn.weight', 'attn.c_proj.weight', 'mlp.c_fc.weight', 'mlp.c_proj.weight']
    # basically the openai checkpoints use a "Conv1D" module, but we only want to use a vanilla Linear
    # this means that we have to transpose these weights when we import them
    print(set(sd_keys) - set(sd_keys_hf))
    print(set(sd_keys_hf) - set(sd_keys))
    assert len(sd_keys_hf) == len(sd_keys), f"mismatched keys: {len(sd_keys_hf)} != {len(sd_keys)}"
    for k in sd_keys_hf:
        if any(k.endswith(w) for w in transposed):
            # special treatment for the Conv1D weights we need to transpose
            assert sd_hf[k].shape[::-1] == sd[k].shape
            with torch.no_grad():
                sd[k].copy_(sd_hf[k].t())
        else:
            # vanilla copy over the other parameters
            assert sd_hf[k].shape == sd[k].shape
            with torch.no_grad():
                sd[k].copy_(sd_hf[k])

    return model

  def forward(self, idx):
    # idx has shape (B,T)
    B, T = idx.shape
    tok_emb = self.transformer['wte'](idx) # (B,T,C)
    pos_emb = self.transformer['wpe'](torch.arange(T)) # (T,C)
    x = tok_emb + pos_emb # (B,T,C), pos_emb gets right aligned and broadcast across B
    for block in self.transformer['h']:
      x = block(x)
    x = self.transformer['ln_f'](x)
    logits = self.lm_head(x) # (B,T,vocab_size)
    return logits

# ----------- Load the weights ------------
model = GPT.from_pretrained('gpt2')
print("Loading weights didn't crash!")
print(model)

# ----------- check if logits match ------------
model_hf = GPT2LMHeadModel.from_pretrained("gpt2")
tok = GPT2Tokenizer.from_pretrained("gpt2")
idx = tok("Hello, I'm a language model,", return_tensors="pt").input_ids   # (1, T)

model.eval()
model_hf.eval()

with torch.no_grad():
  logits = model(idx) # (1,T,vocab_size)
  logits_hf = model_hf(idx).logits # (1,T,vocab_size)

print(f'the max logit diff: {(logits - logits_hf).abs().max():.6f}')
print(f'the max logit diff: {(logits - logits_hf).abs().mean():.6f}')
