# Loading GPT-2 weights

GPT-2 small (124M) written in PyTorch, with OpenAI's released weights loaded into it. To check the implementation, I compare its logits with Hugging Face's GPT-2 on the same input.

Based on Andrej Karpathy's "Let's reproduce GPT-2 (124M)" video.

## Result

| Check | Value |
|---|---|
| Largest logit difference vs Hugging Face | 0.000061 |
| Mean logit difference vs Hugging Face | 0.000015 |

Tested on the prompt `Hello, I'm a language model,`. Differences this small are floating-point rounding.

## What changed from [02-gpt](../02-gpt)

| | 02-gpt | GPT-2 small |
|---|---|---|
| Tokens | 65 characters | 50,257 BPE tokens |
| Context length | 256 | 1,024 |
| Layers / heads / embedding size | 6 / 6 / 384 | 12 / 12 / 768 |
| Activation | ReLU | GELU (tanh approximation) |
| Attention | a separate module per head | one layer computes q, k and v for all heads |

## Run it

```
pip install torch transformers
python gpt2.py
```

This downloads the weights, loads them and prints the logit differences. It runs on a CPU.
