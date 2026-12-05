# Transformers from scratch

Building a transformer by hand, then turning it into a flow matching (CondOT) policy for the SO-101 arm.

## Phases

| Folder | Goal | Done when |
|---|---|---|
| `p1_gpt/` | Character level GPT typed by hand from Karpathy's "Let's build GPT" video ([ng-video-lecture](https://github.com/karpathy/ng-video-lecture)) | It writes Shakespeare-like text |
| `p2_cross_attn/` | Add cross attention, masking and positional encodings, following [The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/) | Tokens attend to a second context sequence with correct shapes |
| `p3_flow_toy/` | Non-causal transformer trained with the flow matching loss on toy 2D data, sampled with 20 Euler steps | Samples match the dataset shape (two moons, spiral) |
| `p4_conditional/` | Condition through cross attention, predict a chunk of T_a points | Changing the condition changes the generated chunk |
| `p5_so101/` | SO-101 demos: 5 normalized joint angles, camera via ResNet-18, eval in Isaac Sim | Policy moves the arm in sim |

Flow matching loss:

L(θ) = E[ ‖u_θ(t·z + (1−t)·ε, t, o) − (z − ε)‖² ],  ε ~ N(0, I)

## Setup

```
pip install -r requirements.txt
```

Install the CUDA build of PyTorch from https://pytorch.org/get-started/locally/ if you want GPU training.
