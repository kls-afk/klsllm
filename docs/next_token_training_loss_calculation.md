# MiniMind next-token training loss: a complete numerical example

This document follows the training behavior implemented in:

- [`model/model_minimind.py`](../model/model_minimind.py)
- [`dataset/lm_dataset.py`](../dataset/lm_dataset.py)
- [`trainer/train_pretrain.py`](../trainer/train_pretrain.py)

It derives the shifted next-token targets, cross-entropy loss, mean reduction,
logit gradients, hidden-state gradients, and LM-head gradient from explicit
numbers. A runnable PyTorch verification appears at the end.

## 1. What is real and what is simplified

MiniMind-64M uses:

- hidden size `H = 768`
- vocabulary size `V = 6400`
- 8 decoder blocks
- a tied token-embedding and LM-head weight of shape `[6400, 768]`

The numerical example uses:

- toy hidden size `H = 2`
- toy vocabulary size `V = 6`
- one sequence of length `T = 6`

Only the dimensions and chosen numbers are simplified. MiniMind uses the same
operations:

1. process the complete training sequence
2. produce one vocabulary-logit vector at every position
3. discard the final-position logits
4. shift labels one position left relative to predictions
5. ignore targets equal to `-100`
6. calculate mean cross-entropy over valid targets
7. backpropagate the loss
8. accumulate and clip gradients
9. update parameters with AdamW

The toy hidden states and weights below are explicitly defined. They are not
claimed to come from a trained MiniMind checkpoint.

## 2. Training processes the complete sequence

Training normally does not use a KV cache. For a batch with shape `[B, T]`, the
whole token sequence enters every decoder block:

```text
input IDs                   [B, T]
token embeddings            [B, T, 768]
block 1 output              [B, T, 768]
...
block 8 output              [B, T, 768]
final normalized states     [B, T, 768]
LM-head logits              [B, T, 6400]
```

Processing all positions together does not permit future information leakage.
The causal attention mask restricts position `t` to positions `0` through `t`.
The tensor is parallel; the information flow remains causal.

## 3. Toy vocabulary and training sequence

Use this vocabulary:

| Token ID | Token |
|---:|---|
| 0 | `<pad>` |
| 1 | `<bos>` |
| 2 | `I` |
| 3 | ` like` |
| 4 | ` pizza` |
| 5 | `<eos>` |

The tokenized training sequence is:

```text
text-like form: <bos> I like pizza <eos> <pad>
input_ids:      [1,    2, 3,   4,    5,    0]
shape:          [1, 6]
```

`PretrainDataset` initially clones `input_ids` into `labels`, then replaces pad
positions with `-100`:

```text
labels: [1, 2, 3, 4, 5, -100]
shape:  [1, 6]
```

`-100` is not a vocabulary token. It is the sentinel value used by
`torch.nn.functional.cross_entropy` to ignore a target.

## 4. Final hidden states

After the decoder blocks and final RMSNorm, define these toy hidden states:

$$
H =
\begin{bmatrix}
2.0 & 0.2 \\
0.1 & 2.0 \\
1.5 & 1.5 \\
-0.5 & 2.0 \\
0.0 & 0.0 \\
0.3 & -0.2
\end{bmatrix}
$$

The rows correspond to:

```text
position 0: <bos>
position 1: I
position 2: like
position 3: pizza
position 4: <eos>
position 5: <pad>
```

The toy shape is `[1, 6, 2]`. MiniMind's real shape is `[B, T, 768]`.

Each row already contains information from all causally visible positions at
that point. For example, the hidden state at `pizza` may contain information
from `<bos>`, `I`, `like`, and `pizza`, but not from the later `<eos>` token.

## 5. Tied language-model head

Define the toy tied embedding/LM-head matrix:

$$
W =
\begin{bmatrix}
0.0 & 0.0 \\
0.5 & -0.5 \\
1.0 & 0.0 \\
0.0 & 1.0 \\
1.0 & 1.0 \\
-1.0 & 1.0
\end{bmatrix}
$$

Its shape is `[6, 2]`. Row `v` belongs to vocabulary token `v`.

For a hidden state $h=[a,b]$, the bias-free LM head calculates:

$$
z = hW^T
$$

With this particular matrix, that expands to:

$$
z = [0,\ 0.5a-0.5b,\ a,\ b,\ a+b,\ -a+b]
$$

This formula makes every logit below directly auditable.

### Position 0: `<bos>`

For $h_0=[2.0,0.2]$:

$$
z_0 = [0,\ 0.5(2)-0.5(0.2),\ 2,\ 0.2,\ 2+0.2,\ -2+0.2]
$$

$$
z_0 = [0,\ 0.9,\ 2.0,\ 0.2,\ 2.2,\ -1.8]
$$

### Position 1: `I`

For $h_1=[0.1,2.0]$:

$$
z_1 = [0,\ 0.05-1.0,\ 0.1,\ 2.0,\ 2.1,\ -0.1+2.0]
$$

$$
z_1 = [0,\ -0.95,\ 0.1,\ 2.0,\ 2.1,\ 1.9]
$$

### Position 2: `like`

For $h_2=[1.5,1.5]$:

$$
z_2 = [0,\ 0,\ 1.5,\ 1.5,\ 3.0,\ 0]
$$

### Position 3: `pizza`

For $h_3=[-0.5,2.0]$:

$$
z_3 = [0,\ -0.25-1.0,\ -0.5,\ 2.0,\ 1.5,\ 0.5+2.0]
$$

$$
z_3 = [0,\ -1.25,\ -0.5,\ 2.0,\ 1.5,\ 2.5]
$$

### Position 4: `<eos>`

For $h_4=[0,0]$:

$$
z_4 = [0,0,0,0,0,0]
$$

### Position 5: `<pad>`

For $h_5=[0.3,-0.2]$:

$$
z_5 = [0,\ 0.15+0.1,\ 0.3,\ -0.2,\ 0.1,\ -0.3-0.2]
$$

$$
z_5 = [0,\ 0.25,\ 0.3,\ -0.2,\ 0.1,\ -0.5]
$$

The complete logits tensor is:

$$
Z =
\begin{bmatrix}
0 & 0.9 & 2.0 & 0.2 & 2.2 & -1.8 \\
0 & -0.95 & 0.1 & 2.0 & 2.1 & 1.9 \\
0 & 0 & 1.5 & 1.5 & 3.0 & 0 \\
0 & -1.25 & -0.5 & 2.0 & 1.5 & 2.5 \\
0 & 0 & 0 & 0 & 0 & 0 \\
0 & 0.25 & 0.3 & -0.2 & 0.1 & -0.5
\end{bmatrix}
$$

Its toy shape is `[1, 6, 6]`. MiniMind's real shape is `[B, T, 6400]`.

## 6. Shift predictions and targets

MiniMind shifts inside `MiniMindForCausalLM.forward`:

```python
x = logits[..., :-1, :]
y = labels[..., 1:]
```

For the example:

```text
x = logits at positions [0, 1, 2, 3, 4]
y = labels at positions [1, 2, 3, 4, 5]
```

The resulting training pairs are:

| Logit position | Visible input ending at | Target ID | Target token | Used? |
|---:|---|---:|---|---|
| 0 | `<bos>` | 2 | `I` | yes |
| 1 | `<bos> I` | 3 | ` like` | yes |
| 2 | `<bos> I like` | 4 | ` pizza` | yes |
| 3 | `<bos> I like pizza` | 5 | `<eos>` | yes |
| 4 | `<bos> I like pizza <eos>` | -100 | ignored | no |

Position 5 logits are discarded because there is no label to their right.
Position 4 logits remain in `x`, but their target is `-100`, so they contribute
neither loss nor gradient.

Shapes are:

```text
x: [1, 5, 6]
y: [1, 5]
```

MiniMind flattens them for cross-entropy:

```text
x.view(-1, 6): [5, 6]
y.view(-1):    [5]
```

In the real model, the flattened prediction shape is
`[B * (T - 1), 6400]`.

## 7. Cross-entropy formula

For one valid position with logits $z$ and correct token ID $y$:

$$
p_v = \frac{e^{z_v}}{\sum_j e^{z_j}}
$$

$$
L = -\log p_y
$$

An equivalent, numerically stable expression is:

$$
L = \operatorname{LSE}(z)-z_y
$$

where:

$$
\operatorname{LSE}(z)
= m + \log\left(\sum_j e^{z_j-m}\right),
\qquad m=\max_j z_j
$$

Subtracting $m$ prevents unnecessarily large exponentials and does not change
the softmax probabilities.

### Why the stable LSE expression is equivalent

The original log-sum-exp definition is:

$$
\operatorname{LSE}(z)=\log\left(\sum_j e^{z_j}\right)
$$

Let $m$ be the largest logit:

$$
m=\max_j z_j
$$

Every exponential can be factored as:

$$
e^{z_j}=e^m e^{z_j-m}
$$

Substituting this into the original definition gives:

$$
\operatorname{LSE}(z)
=\log\left(\sum_j e^m e^{z_j-m}\right)
$$

Because $e^m$ is common to every term, it can be factored out of the sum:

$$
\operatorname{LSE}(z)
=\log\left(e^m\sum_j e^{z_j-m}\right)
$$

Using $\log(ab)=\log(a)+\log(b)$ and $\log(e^m)=m$:

$$
\operatorname{LSE}(z)
=m+\log\left(\sum_j e^{z_j-m}\right)
$$

This changes only how the value is calculated, not its mathematical value.
Because $m$ is the maximum logit, every shifted value satisfies:

$$
z_j-m\leq 0
$$

Therefore every exponential $e^{z_j-m}$ is between 0 and 1, avoiding very
large intermediate numbers.

For example, consider:

$$
z=[1000,999,998]
$$

Calculating $e^{1000}$ directly may overflow. The stable calculation uses:

$$
m=1000
$$

$$
z-m=[0,-1,-2]
$$

$$
\sum_j e^{z_j-m}
=e^0+e^{-1}+e^{-2}
=1+0.367879+0.135335
=1.503214
$$

Thus:

$$
\operatorname{LSE}(z)
=1000+\log(1.503214)
=1000.407606
$$

### Why negative log probability equals LSE minus the target logit

Softmax assigns this probability to the correct token $y$:

$$
p_y=\frac{e^{z_y}}{\sum_j e^{z_j}}
$$

Cross-entropy for that target is:

$$
L=-\log p_y
$$

Substitute the softmax expression:

$$
L=-\log\left(\frac{e^{z_y}}{\sum_j e^{z_j}}\right)
$$

Using $\log(a/b)=\log(a)-\log(b)$:

$$
L=-\left[
\log(e^{z_y})
-\log\left(\sum_j e^{z_j}\right)
\right]
$$

Because $\log(e^{z_y})=z_y$ and the second term is
$\operatorname{LSE}(z)$:

$$
L=-z_y+\operatorname{LSE}(z)
$$

Therefore:

$$
\boxed{L=\operatorname{LSE}(z)-z_y}
$$

For a numerical check, let:

$$
z=[1,2,3],\qquad y=2
$$

Here, $y=2$ means the zero-based target index is 2, so $z_y=3$. Then:

$$
\operatorname{LSE}(z)
=\log(e^1+e^2+e^3)
\approx3.407606
$$

The LSE form gives:

$$
L=3.407606-3=0.407606
$$

The softmax probability form gives:

$$
p_y=\frac{e^3}{e^1+e^2+e^3}\approx0.665241
$$

$$
-\log(0.665241)\approx0.407606
$$

Both forms produce the same loss. In practice, cross-entropy implementations
use the stable LSE form rather than first constructing potentially enormous
exponentials.

## 8. Loss for position 0: predict `I`

The logits are:

$$
z_0=[0,0.9,2.0,0.2,2.2,-1.8]
$$

The target is token ID `2`, whose logit is $z_{0,2}=2.0$.

The maximum is:

$$
m_0=2.2
$$

Shifted logits:

$$
z_0-m_0=[-2.2,-1.3,-0.2,-2.0,0,-4.0]
$$

Exponentials:

$$
[0.110803,0.272532,0.818731,0.135335,1.000000,0.018316]
$$

Their sum is:

$$
S_0=2.355717
$$

Therefore:

$$
\operatorname{LSE}(z_0)=2.2+\log(2.355717)=3.056845
$$

The complete probability vector is:

$$
p_0=[0.047036,0.115690,0.347551,0.057450,0.424499,0.007775]
$$

The target probability and loss are:

$$
p_0(\text{I})=0.347551
$$

$$
L_0=3.056845-2.0=1.056845
$$

## 9. Loss for position 1: predict `like`

The logits and target are:

$$
z_1=[0,-0.95,0.1,2.0,2.1,1.9],\qquad y_1=3
$$

The target logit is $2.0$, and the maximum is $m_1=2.1$.

Shifted logits:

$$
[-2.1,-3.05,-2.0,-0.1,0,-0.2]
$$

Exponentials:

$$
[0.122456,0.047359,0.135335,0.904837,1.000000,0.818731]
$$

$$
S_1=3.028719
$$

$$
\operatorname{LSE}(z_1)=2.1+\log(3.028719)=3.208140
$$

Probability vector:

$$
p_1=[0.040432,0.015637,0.044684,0.298753,0.330173,0.270322]
$$

Target probability and loss:

$$
p_1(\text{like})=0.298753
$$

$$
L_1=3.208140-2.0=1.208140
$$

## 10. Loss for position 2: predict `pizza`

The logits and target are:

$$
z_2=[0,0,1.5,1.5,3.0,0],\qquad y_2=4
$$

The target logit and maximum are both $3.0$.

Shifted logits:

$$
[-3,-3,-1.5,-1.5,0,-3]
$$

Exponentials:

$$
[0.049787,0.049787,0.223130,0.223130,1.000000,0.049787]
$$

$$
S_2=1.595622
$$

$$
\operatorname{LSE}(z_2)=3.0+\log(1.595622)=3.467263
$$

Probability vector:

$$
p_2=[0.031202,0.031202,0.139839,0.139839,0.626715,0.031202]
$$

Target probability and loss:

$$
p_2(\text{pizza})=0.626715
$$

$$
L_2=3.467263-3.0=0.467263
$$

## 11. Loss for position 3: predict `<eos>`

The logits and target are:

$$
z_3=[0,-1.25,-0.5,2.0,1.5,2.5],\qquad y_3=5
$$

The target logit and maximum are both $2.5$.

Shifted logits:

$$
[-2.5,-3.75,-3.0,-0.5,-1.0,0]
$$

Exponentials:

$$
[0.082085,0.023518,0.049787,0.606531,0.367879,1.000000]
$$

$$
S_3=2.129800
$$

$$
\operatorname{LSE}(z_3)=2.5+\log(2.129800)=3.256028
$$

Probability vector:

$$
p_3=[0.038541,0.011042,0.023376,0.284783,0.172730,0.469528]
$$

Target probability and loss:

$$
p_3(\text{<eos>})=0.469528
$$

$$
L_3=3.256028-2.5=0.756028
$$

## 12. Ignored padding position

The fifth shifted target is `-100`:

```text
prediction: logits at position 4
target:     -100
```

Because MiniMind calls cross-entropy with `ignore_index=-100`, this position is
excluded from both the numerator and denominator of the mean. It contributes:

```text
loss contribution: 0
gradient to all six position-4 logits: [0, 0, 0, 0, 0, 0]
```

This is not equivalent to training the model to predict token ID `0`. It means
that no prediction is supervised at this position.

## 13. Mean loss

There are four valid targets, not five. The default cross-entropy reduction is
the arithmetic mean over valid targets:

$$
L_{\text{mean}}
=\frac{L_0+L_1+L_2+L_3}{4}
$$

$$
L_{\text{mean}}
=\frac{1.056845+1.208140+0.467263+0.756028}{4}
$$

$$
L_{\text{mean}}=0.872069
$$

Displayed values are rounded; PyTorch performs the calculation with the full
floating-point values.

A corresponding token-level perplexity is:

$$
\operatorname{PPL}=e^{L_{\text{mean}}}
$$

$$
\operatorname{PPL}=e^{0.872069}=2.391855
$$

Perplexity is a reporting transformation of the loss. MiniMind backpropagates
the cross-entropy value, not perplexity.

## 14. Gradient with respect to logits

For one valid position, the derivative of unreduced cross-entropy is:

$$
\frac{\partial L_i}{\partial z_{i,v}}
=p_{i,v}-\mathbb{1}[v=y_i]
$$

Because MiniMind averages four valid positions:

$$
\frac{\partial L_{\text{mean}}}{\partial z_{i,v}}
=\frac{p_{i,v}-\mathbb{1}[v=y_i]}{4}
$$

For the first position, the target is token `2`. Therefore:

$$
p_0-\operatorname{onehot}(2)
=
[0.047036,0.115690,-0.652449,0.057450,0.424499,0.007775]
$$

Dividing by four gives:

$$
[0.011759,0.028922,-0.163112,0.014362,0.106125,0.001944]
$$

All four valid-position gradients are:

$$
\frac{\partial L_{\text{mean}}}{\partial Z_{\text{valid}}}
=
\begin{bmatrix}
0.011759 & 0.028922 & -0.163112 & 0.014362 & 0.106125 & 0.001944 \\
0.010108 & 0.003909 & 0.011171 & -0.175312 & 0.082543 & 0.067581 \\
0.007801 & 0.007801 & 0.034960 & 0.034960 & -0.093321 & 0.007801 \\
0.009635 & 0.002761 & 0.005844 & 0.071196 & 0.043182 & -0.132618
\end{bmatrix}
$$

At every row, the gradient components sum to approximately zero. Increasing
all logits by the same constant does not change softmax, so the loss has no
gradient in that common-shift direction.

The correct-token component is negative. Gradient descent therefore tends to
increase the correct token's logit. Incorrect-token components are positive,
so gradient descent tends to decrease those logits.

## 15. Gradient with respect to hidden states

The LM head is:

$$
z_i=h_iW^T
$$

Let $g_i=\partial L/\partial z_i$. Then:

$$
\frac{\partial L}{\partial h_i}=g_iW
$$

For the four valid positions:

$$
\frac{\partial L}{\partial H_{\text{valid}}}
=
\begin{bmatrix}
-0.044470 & 0.107970 \\
0.028088 & -0.027143 \\
-0.062262 & -0.054461 \\
0.183025 & -0.019620
\end{bmatrix}
$$

These gradients continue backward through final RMSNorm, decoder block 8,
block 7, and so on to the token embeddings.

Although the ignored and discarded positions receive no direct LM-head loss,
earlier hidden states can still receive gradients indirectly through causal
attention when they help later valid positions make predictions.

## 16. LM-head gradient

For the output use of the shared matrix:

$$
\frac{\partial L}{\partial W}
=\sum_i g_i^T h_i
$$

For this example, the LM-head-only contribution is:

$$
\left.\frac{\partial L}{\partial W}\right|_{\text{head}}
=
\begin{bmatrix}
0.031412 & 0.053539 \\
0.068556 & 0.030825 \\
-0.275590 & 0.053847 \\
0.028035 & -0.152920 \\
0.058931 & 0.132694 \\
0.088655 & -0.117985
\end{bmatrix}
$$

MiniMind ties `lm_head.weight` to `embed_tokens.weight`. Consequently, this is
not the shared parameter's complete gradient. The same parameter also receives
gradient through its input-embedding use:

$$
\frac{\partial L}{\partial W_{\text{shared}}}
=
\left.\frac{\partial L}{\partial W}\right|_{\text{head}}
+
\left.\frac{\partial L}{\partial W}\right|_{\text{embedding path}}
$$

PyTorch accumulates both contributions into one `.grad` tensor. The optimizer
updates the shared parameter once per optimizer step.

## 17. Backpropagation through the decoder

The gradient flow is conceptually:

```text
mean cross-entropy
    -> valid logits
    -> tied LM head
    -> final hidden states
    -> final RMSNorm
    -> block 8 MLP and attention paths
    -> block 7
    -> ...
    -> block 1
    -> token embeddings
```

Residual connections split gradient into a direct skip path and a transformed
path. Attention also sends gradients from a later prediction to earlier causal
positions through the Q/K/V calculations.

Labels and token IDs are integer data, so gradients are not calculated with
respect to them. Gradients are calculated with respect to learned floating-point
parameters.

## 18. MiniMind pretraining optimizer flow

For dense MiniMind pretraining, `aux_loss` is zero. The trainer effectively
performs:

```python
res = model(input_ids, labels=labels)
loss = res.loss / accumulation_steps
scaler.scale(loss).backward()
```

The default `accumulation_steps` is 8. Dividing each microbatch loss by 8 makes
the accumulated gradient correspond to the average of eight microbatch
objectives, assuming all eight are present.

At the accumulation boundary, the trainer performs:

```python
scaler.unscale_(optimizer)
torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
scaler.step(optimizer)
scaler.update()
optimizer.zero_grad(set_to_none=True)
```

The default gradient-norm clipping threshold is `1.0`. If the global gradient
norm is above that threshold, all parameter gradients are scaled down together.

The optimizer is AdamW. Unlike plain SGD, AdamW maintains moving averages of
gradients and squared gradients and applies decoupled weight decay. Therefore,
the exact parameter change cannot be obtained from the current gradient and
learning rate alone; it also depends on the optimizer state and AdamW
hyperparameters.

Mixed-precision gradient scaling changes numerical execution but is undone
before clipping and the optimizer step. It does not intentionally change the
mathematical objective.

## 19. Pretraining and SFT masks differ

For pretraining, labels generally equal the input IDs except that padding is
replaced with `-100`. The model learns to predict every non-padding next token.

For supervised fine-tuning, `SFTDataset` initializes labels to `-100` and fills
only assistant-response regions with actual token IDs. Prompt and user-message
positions still provide causal context, but they do not directly contribute
cross-entropy targets.

The model-side loss calculation is the same in both cases. The label mask
determines which positions are supervised.

## 20. Runnable verification

This script reproduces the complete toy calculation with PyTorch float64. It
asserts the logits, shifted targets, mean loss, perplexity, logit gradients,
hidden-state gradients, LM-head gradient, and zero gradient at the ignored
position.

```python
import math

import torch
import torch.nn.functional as F

W = torch.tensor(
    [
        [0.0, 0.0],
        [0.5, -0.5],
        [1.0, 0.0],
        [0.0, 1.0],
        [1.0, 1.0],
        [-1.0, 1.0],
    ],
    dtype=torch.float64,
    requires_grad=True,
)

H = torch.tensor(
    [
        [2.0, 0.2],
        [0.1, 2.0],
        [1.5, 1.5],
        [-0.5, 2.0],
        [0.0, 0.0],
        [0.3, -0.2],
    ],
    dtype=torch.float64,
    requires_grad=True,
)

labels = torch.tensor([[1, 2, 3, 4, 5, -100]])
logits = (H @ W.T).unsqueeze(0)
logits.retain_grad()

x = logits[..., :-1, :].contiguous()
y = labels[..., 1:].contiguous()
loss = F.cross_entropy(
    x.view(-1, x.size(-1)),
    y.view(-1),
    ignore_index=-100,
)

valid_logits = x[0, :4]
valid_probabilities = torch.softmax(valid_logits, dim=-1)
per_token_losses = F.cross_entropy(
    valid_logits,
    y[0, :4],
    reduction="none",
)
perplexity = torch.exp(loss)

expected_logits = torch.tensor(
    [
        [0.0, 0.9, 2.0, 0.2, 2.2, -1.8],
        [0.0, -0.95, 0.1, 2.0, 2.1, 1.9],
        [0.0, 0.0, 1.5, 1.5, 3.0, 0.0],
        [0.0, -1.25, -0.5, 2.0, 1.5, 2.5],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.25, 0.3, -0.2, 0.1, -0.5],
    ],
    dtype=torch.float64,
)
expected_probabilities = torch.tensor(
    [
        [0.047036, 0.115690, 0.347551, 0.057450, 0.424499, 0.007775],
        [0.040432, 0.015637, 0.044684, 0.298753, 0.330173, 0.270322],
        [0.031202, 0.031202, 0.139839, 0.139839, 0.626715, 0.031202],
        [0.038541, 0.011042, 0.023376, 0.284783, 0.172730, 0.469528],
    ],
    dtype=torch.float64,
)
expected_losses = torch.tensor(
    [1.056845, 1.208140, 0.467263, 0.756028],
    dtype=torch.float64,
)
expected_logit_gradients = torch.tensor(
    [
        [0.011759, 0.028922, -0.163112, 0.014362, 0.106125, 0.001944],
        [0.010108, 0.003909, 0.011171, -0.175312, 0.082543, 0.067581],
        [0.007801, 0.007801, 0.034960, 0.034960, -0.093321, 0.007801],
        [0.009635, 0.002761, 0.005844, 0.071196, 0.043182, -0.132618],
    ],
    dtype=torch.float64,
)
expected_hidden_gradients = torch.tensor(
    [
        [-0.044470, 0.107970],
        [0.028088, -0.027143],
        [-0.062262, -0.054461],
        [0.183025, -0.019620],
    ],
    dtype=torch.float64,
)
expected_weight_gradient = torch.tensor(
    [
        [0.031412, 0.053539],
        [0.068556, 0.030825],
        [-0.275590, 0.053847],
        [0.028035, -0.152920],
        [0.058931, 0.132694],
        [0.088655, -0.117985],
    ],
    dtype=torch.float64,
)

atol = 5e-6
torch.testing.assert_close(logits[0], expected_logits, atol=atol, rtol=0)
torch.testing.assert_close(
    valid_probabilities,
    expected_probabilities,
    atol=atol,
    rtol=0,
)
torch.testing.assert_close(per_token_losses, expected_losses, atol=atol, rtol=0)
torch.testing.assert_close(
    loss,
    torch.tensor(0.872069, dtype=torch.float64),
    atol=atol,
    rtol=0,
)
torch.testing.assert_close(
    perplexity,
    torch.tensor(2.391855, dtype=torch.float64),
    atol=atol,
    rtol=0,
)

loss.backward()

torch.testing.assert_close(
    logits.grad[0, :4],
    expected_logit_gradients,
    atol=atol,
    rtol=0,
)
torch.testing.assert_close(
    logits.grad[0, 4],
    torch.zeros(6, dtype=torch.float64),
)
torch.testing.assert_close(
    logits.grad[0, 5],
    torch.zeros(6, dtype=torch.float64),
)
torch.testing.assert_close(
    H.grad[:4],
    expected_hidden_gradients,
    atol=atol,
    rtol=0,
)
torch.testing.assert_close(H.grad[4:], torch.zeros_like(H.grad[4:]))
torch.testing.assert_close(
    W.grad,
    expected_weight_gradient,
    atol=atol,
    rtol=0,
)

print("shifted targets:", y)
print("valid probabilities:\n", valid_probabilities)
print("per-token losses:", per_token_losses)
print("mean loss:", loss.item())
print("perplexity:", math.exp(loss.item()))
print("valid logit gradients:\n", logits.grad[0, :4])
print("ignored-position gradient:", logits.grad[0, 4])
print("valid hidden gradients:\n", H.grad[:4])
print("LM-head weight gradient:\n", W.grad)
print("all assertions passed")
```
