import torch
import torch.nn as nn
from torch.nn import functional as F
import time

# ------- hyperparameters -------
batch_size = 64
block_size = 256 # aka context length
train_steps = 5_000
eval_interval = 500
eval_steps = 100
lr = 2e-4
n_head = 6
n_layer = 6
n_embed = 6*64
dropout = 0.2
device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else 'cpu'

# ------- read text and build vocab, encode, decode -------

torch.manual_seed(1337)

# run this once
# wget https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
with open('input.txt', 'r', encoding='utf-8') as f:
  text = f.read()

vocab = sorted(list(set(text)))
vocab_size = len(vocab)
stoi = {s:i for i, s in enumerate(vocab)}
itos = {i:s for i, s in enumerate(vocab)}
encode = lambda s: [stoi[c] for c in s]
decode = lambda l: "".join([itos[i] for i in l])

# ------- train / val split and get_batch -------
data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9*len(data))
train_data = data[:n]
val_data = data[n:]

def get_batch(split):
  data = train_data if split == 'train' else val_data
  ix = torch.randint(len(data) - block_size, (batch_size,))
  x = torch.stack([data[i:i+block_size] for i in ix])
  y = torch.stack([data[i+1:i+block_size+1] for i in ix])
  x, y = x.to(device), y.to(device)
  return x, y

# ------- Components of the Model -------
class Head(nn.Module):
  def __init__(self, head_size):
    super().__init__()
    B,T,C = batch_size, block_size, n_embed
    self.key = nn.Linear(C, head_size, bias=False)
    self.query = nn.Linear(C, head_size, bias=False)
    self.value = nn.Linear(C, head_size, bias=False)
    self.register_buffer('tril', torch.tril(torch.ones(T,T)))
    self.dropout = nn.Dropout(dropout)

  def forward(self, x):
    k = self.key(x) # (B,T,head_size)
    q = self.query(x) # (B,T,head_size)
    v = self.value(x) # (B,T,head_size)
    B,T,head_size = k.shape
    wei = q @ k.transpose(-2,-1) * head_size**-0.5 # (B,T,T)
    wei = wei.masked_fill(self.tril[:T,:T] == 0, float('-inf')) # (B,T,T)
    wei = F.softmax(wei, dim=-1) # softmax along rows
    wei = self.dropout(wei)
    out = wei @ v # (B,T,T) @ (B,T,head_size) -> (B,T,head_size)
    return out

class MultiHeadAttention(nn.Module):
  def __init__(self, num_heads, head_size):
    super().__init__()
    self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
    self.proj = nn.Linear(n_embed, n_embed)
    self.dropout = nn.Dropout(dropout)

  def forward(self, x):
    out = torch.cat([h(x) for h in self.heads], dim=-1) # (B,T,head_size*num_heads)
    out = self.proj(out)
    out = self.dropout(out)
    return out

class FeedForward(nn.Module):
  def __init__(self, n_embed):
    super().__init__()
    self.net = nn.Sequential(
        nn.Linear(n_embed, 4*n_embed),
        nn.ReLU(),
        nn.Linear(4*n_embed, n_embed),
        nn.Dropout(dropout),
    )
  
  def forward(self, x):
    return self.net(x)

class Block(nn.Module):
  '''A transformer block'''
  def __init__(self, n_embed, num_heads):
    super().__init__()
    head_size = n_embed // num_heads
    self.sa = MultiHeadAttention(num_heads, head_size)
    self.ffwd = FeedForward(n_embed)
    self.ln1 = nn.LayerNorm(n_embed)
    self.ln2 = nn.LayerNorm(n_embed)

  def forward(self, x):
    x = x + self.sa(self.ln1(x)) # residual connections
    x = x + self.ffwd(self.ln2(x)) # residual connections
    return x

# ------- build the GPT model -------
class GPTLanguageModel(nn.Module):
  def __init__(self):
    super().__init__()
    self.token_embedding_table = nn.Embedding(vocab_size, n_embed)
    self.position_embedding_table = nn.Embedding(block_size, n_embed)
    self.blocks = nn.Sequential(*[Block(n_embed, num_heads=n_head) for _ in range(n_layer)])
    self.ln_f = nn.LayerNorm(n_embed)
    self.lm_head = nn.Linear(n_embed, vocab_size)
    self.apply(self._init_weights)

  # initialize weights with smaller magnitudes than std normal
  def _init_weights(self, module):
    if isinstance(module, nn.Linear):
      torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
      if module.bias is not None:
          torch.nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
        torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

  def forward(self, idx, targets=None):
    # idx and targets both have shape (B,T)
    B, T = idx.shape
    tok_emb = self.token_embedding_table(idx) # (B,T,C)
    pos_emb = self.position_embedding_table(torch.arange(T, device=device)) # (T,C)
    x = tok_emb + pos_emb # (B,T,C), pos_emb gets right aligned and broadcast across B
    x = self.blocks(x) # (B,T,C)
    x = self.ln_f(x)
    logits = self.lm_head(x) # (B,T,vocab_size)

    if targets is None:
      loss = None
    else:
      # cross-entropy expects the 2nd dim to be the channel
      # so we reshape the logits and targets
      B, T, C = logits.shape
      logits = logits.view(B*T, C) # reshape to (B*T,C)
      targets = targets.view(B*T,) # reshape to (B*T,) a flat list
      loss = F.cross_entropy(logits, targets)

    return logits, loss

  def generate(self, idx, max_new_tokens):
    for _ in range(max_new_tokens):
      # get predictions
      idx_cond = idx[:, -block_size:]
      logits, loss = self(idx_cond) # logits: (B,T,C)
      # get just last token
      logits = logits[:, -1, :] # (B,C)
      # convert to probs with softmax
      probs = F.softmax(logits, dim=1) # (B,C)
      # sample from distribution
      idx_next = torch.multinomial(probs, num_samples=1) # (B,1)
      # concatenate the prediction
      idx = torch.cat([idx, idx_next], dim=1) # (B,T) -> (B,T+1)
    return idx

model = GPTLanguageModel()
m = model.to(device)
print(f'{sum(p.numel() for p in m.parameters())/1e6} M parameters')

# ------- optimizer and training loop -------
optimizer = torch.optim.AdamW(params=m.parameters(), lr=lr)

@torch.no_grad()
def estimate_loss():
  '''estimate the train / val loss over `eval_steps` batches'''
  out = {}
  m.eval()
  for split in ['train', 'val']:
    losses = torch.zeros(eval_steps)
    for step in range(eval_steps):
      xb, yb = get_batch(split)
      _, loss = m(xb, yb)
      losses[step] = loss
    out[split] = losses.mean()
  m.train()
  return out

start = time.perf_counter() # time the training loop

for step in range(train_steps):

  # logging
  if (step % eval_interval == 0) or (step == train_steps - 1):
    losses = estimate_loss()
    train_loss = losses['train']
    val_loss = losses['val']
    print(f'steps = {step}/{train_steps}, train loss = {train_loss:.4f}, val loss = {val_loss:.4f}')

  # sample training data
  xb, yb = get_batch('train')

  # forward / backward pass
  optimizer.zero_grad(set_to_none=True)
  _, loss = m(xb, yb)
  loss.backward()
  optimizer.step()

elapsed = time.perf_counter() - start
print(f'Training time: {elapsed:.1f} s')

torch.save(m.state_dict(), 'gpt.pt') # save the weights

# ------- generate some text -------
m.eval()
idx_start = torch.zeros([1,1], dtype=torch.long, device=device)
response = m.generate(idx_start, max_new_tokens=500)[0].tolist()
print(decode(response))
open('gpt_output.txt', 'w').write(decode(m.generate(idx_start, max_new_tokens=10000)[0].tolist()))
