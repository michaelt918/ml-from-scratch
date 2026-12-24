import torch
import torch.nn as nn
from torch.nn import functional as F

# ------- hyperparameters -------
batch_size = 32
block_size = 32 # aka context length
train_steps = 5_000
eval_interval = 500
eval_steps = 250
lr = 1e-2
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

# ------- build the bigram model -------
class BigramLanguageModel(nn.Module):
  def __init__(self, vocab_size):
    super().__init__()
    self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

  def forward(self, idx, targets=None):
    # idx and targets both have shape (B,T)
    logits = self.token_embedding_table(idx) # (B,T,C)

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
      logits, loss = self(idx) # logits: (B,T,C)
      # get just last token
      logits = logits[:, -1, :] # (B,C)
      # convert to probs with softmax
      probs = F.softmax(logits, dim=1) # (B,C)
      # sample from distribution
      idx_next = torch.multinomial(probs, num_samples=1) # (B,1)
      # concatenate the prediction
      idx = torch.cat([idx, idx_next], dim=1) # (B,T) -> (B,T+1)
    return idx

model = BigramLanguageModel(vocab_size)
m = model.to(device)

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

for step in range(train_steps):

  # logging
  if step % eval_interval == 0:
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

# ------- generate some text -------
idx_start = torch.zeros([1,1], dtype=torch.long, device=device)
response = m.generate(idx_start, max_new_tokens=500)[0].tolist()
print(decode(response))
