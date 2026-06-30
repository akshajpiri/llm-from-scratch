# LLM From Scratch

A from-scratch implementation of a GPT-style large language model in PyTorch — built end-to-end, from the core transformer architecture through pretraining, modern architectural upgrades, scaling, Mixture of Experts, and full alignment via RLHF.

This isn't a wrapper around an existing model or API. Every component — attention, training loop, fine-tuning, reward modeling, and reinforcement learning — is implemented from first principles to understand exactly how models like ChatGPT and Claude work under the hood.

## What's inside

### 1. Core Transformer Architecture
The foundation: token embeddings, positional encoding, scaled dot-product self-attention, multi-head attention, feed-forward layers, residual connections, and layer normalization — assembled into a full decoder-only transformer block.

### 2. Training a Tiny LLM
A working training loop implementing next-token prediction (causal language modeling), causal attention masking, cross-entropy loss, backpropagation, gradient clipping, and a cosine learning rate schedule with warmup.

### 3. Modernizing the Architecture
Upgrading the original 2017 transformer design to match modern LLMs (LLaMA, Mistral-style):
- RMSNorm in place of LayerNorm
- Pre-norm instead of post-norm
- Rotary Positional Embeddings (RoPE)
- SwiGLU activation
- Grouped Query Attention (GQA)

### 4. Scaling Up
Applying scaling laws to determine the right balance of model size, training data, and compute budget. Covers the parameter-to-data ratio, depth vs. width tradeoffs, and practical considerations like mixed-precision training and gradient checkpointing.

### 5. Mixture of Experts (MoE)
Replacing a single dense feed-forward network with multiple specialized expert networks and a learned router that activates only a subset per token — increasing model capacity without proportionally increasing compute cost.

### 6. Supervised Fine-Tuning (SFT)
Taking the pretrained base model and fine-tuning it on instruction-response pairs so it behaves like an assistant rather than a raw text completion engine.

### 7. Reward Modeling
Training a separate model on human preference data (pairwise response comparisons) to predict response quality — the signal used to drive reinforcement learning in the next stage.

### 8. RLHF with PPO
Using Proximal Policy Optimization to fine-tune the model against the reward model's scores, with clipping and a KL-divergence penalty to keep the model from drifting too far from its fine-tuned baseline while it optimizes for higher reward.

## Pipeline overview

```
Pretraining → Modern Architecture → Scaling/MoE → SFT → Reward Model → RLHF (PPO)
   (learns          (efficiency &        (capacity      (learns to       (learns to       (learns to be
    language)         stability)          & speed)        follow            judge            genuinely
                                                          instructions)     quality)          helpful)
```

This mirrors, at a much smaller scale, the actual pipeline used to train modern production LLMs.

## Why I built this

I wanted to go past "using" LLMs and actually understand the mechanics — the math behind attention, why training is stable (or isn't), how alignment actually works, and why scaling decisions matter. Building each piece by hand was the only way to really internalize it.

## Status

Actively in progress — building and testing each component incrementally.