# GPT from scratch

A character-level GPT in PyTorch, trained on the Tiny Shakespeare dataset. Built while following Andrej Karpathy's "Let's build GPT" video.

![Model architecture](architecture.png)

## Model

| Setting | Value |
|---|---|
| Parameters | 10.79 M |
| Transformer blocks | 6 |
| Attention heads per block | 6 |
| Embedding size | 384 |
| Context length | 256 characters |
| Dropout | 0.2 |
| Vocabulary | 65 characters |

Each block normalizes before attention and before the feed-forward layer, with a residual connection around both.

## Results

| | Loss |
|---|---|
| Train | 0.9523 |
| Validation | 1.5191 |

Trained for 5000 steps on a T4, in 50 minutes.

Sample output:

```
Upon these runs, as Romeo sleep, and to the weep,
So trable that doth with destroy'd appear;
For none enjoy'd to let them entreat them,
To make them a passage of such a need.
Where is the matter? what! what knew thee so?

MENENIUS:
To
What honour is in this honour'd?

SICINIUS:
Come, where are you? remained him,
By and the Caius Marcius sacred?
```

## Files

- `gpt.py`: the model, training loop and text generation
- `gpt-from-scratch.ipynb`: the notebook I worked in
- `gpt.pt`: the trained weights, attached under this repo's Releases

## Run it

```
wget https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
python gpt.py
```

This trains the model from the beginning, so use a GPU.
