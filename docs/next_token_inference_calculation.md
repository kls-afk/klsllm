# MiniMind next-token inference: a complete numerical example

This document follows the inference code in
[`model/model_minimind.py`](../model/model_minimind.py), especially the
`MiniMindForCausalLM.forward` and `MiniMindForCausalLM.generate` methods.

The goal is to show every calculation in the token-selection part of one
generation step. No unexplained intermediate probabilities are assumed.

## 1. What is real and what is simplified

MiniMind-64M uses:

- hidden size `H = 768`
- vocabulary size `V = 6400`
- 8 decoder blocks
- 8 query heads
- 4 key/value heads
- head dimension `96`

Writing all `6400 x 768` LM-head multiplications would require 4,915,200
products for one token position. Therefore, the numerical example below uses:

- toy hidden size `H = 3`
- toy vocabulary size `V = 8`

This changes only the number of rows and columns. The matrix multiplication,
temperature scaling, repetition penalty, top-k filtering, top-p filtering,
softmax, sampling, token append, and KV-cache flow are the same operations used
by MiniMind.

The toy numbers are explicitly defined below. They are not claimed to be logits
from a trained MiniMind checkpoint. Real logits depend on the exact checkpoint,
tokenizer, prompt, and floating-point precision.

## 2. Actual MiniMind inference flow

For one generation iteration, MiniMind performs:

```text
input token IDs
    -> token embeddings
    -> 8 decoder blocks
    -> final RMSNorm
    -> tied language-model head
    -> logits for 6,400 vocabulary tokens
    -> take logits at the last sequence position
    -> temperature scaling (sampling only)
    -> repetition penalty
    -> top-k filtering (sampling only)
    -> top-p filtering (sampling only)
    -> softmax and sampling, or argmax for greedy decoding
    -> next-token ID
    -> append the ID and repeat
```

Cross-entropy loss is not calculated during inference. It is a training-only
operation used when labels are supplied.

## 3. Shapes in the real model

Let:

- `B` be batch size
- `T` be current sequence length
- `H = 768` be hidden size
- `V = 6400` be vocabulary size

The main shapes are:

| Value | Shape |
|---|---:|
| `input_ids` | `[B, T]` |
| token embeddings | `[B, T, 768]` |
| final normalized hidden states | `[B, T, 768]` |
| tied LM-head weight | `[6400, 768]` |
| all logits | `[B, T, 6400]` |
| last-position logits | `[B, 6400]` |
| selected next-token ID | `[B, 1]` |

For batch item `b`, sequence position `t`, and vocabulary token `v`, the
bias-free LM head calculates:

$$
z_{b,t,v} = \sum_{j=0}^{767} h_{b,t,j} W_{v,j}
$$

Here:

- $h_{b,t}$ is the final 768-dimensional hidden state.
- $W_v$ is row `v` of the shared embedding/LM-head matrix.
- $z_{b,t,v}$ is the unnormalized logit for vocabulary token `v`.

The head has no bias. Weight tying means `W` is also the token-embedding matrix.

## 4. Toy vocabulary and prompt

Use this eight-token toy vocabulary:

| Token ID | Token text |
|---:|---|
| 0 | `I` |
| 1 | ` like` |
| 2 | ` cats` |
| 3 | ` pizza` |
| 4 | ` dogs` |
| 5 | ` coding` |
| 6 | `!` |
| 7 | `<eos>` |

The prompt is:

```text
I like
```

Its toy token IDs are:

```text
input_ids = [[0, 1]]
```

Therefore:

```text
B = 1
T = 2
input_ids shape = [1, 2]
```

Token IDs `0` and `1` count as previously seen tokens when applying the
repetition penalty.

## 5. Final hidden state at the last position

After embedding, eight decoder blocks, and final RMSNorm, assume the toy model
produces this last-position hidden state:

$$
h = [1,\ 2,\ -1]
$$

This is the input to the toy language-model head. In real MiniMind, this vector
would contain 768 values instead of 3.

## 6. Language-model head calculation

Define the toy LM-head matrix:

$$
W =
\begin{bmatrix}
0.2 & 0.3 & 0.4 \\
0.2 & 0.7 & 0.4 \\
1.0 & 1.8 & 0.4 \\
0.6 & 1.8 & 0.4 \\
0.4 & 1.5 & 0.4 \\
0.5 & 1.0 & 0.4 \\
0.3 & 0.3 & 0.4 \\
0.0 & 0.1 & 0.4
\end{bmatrix}
$$

Its shape is `[8, 3]`. Each row belongs to one vocabulary token.

Because PyTorch `nn.Linear` uses $hW^T$, each logit is a dot product between
`h` and one row of `W`.

### Token 0: `I`

$$
z_0 = (1)(0.2) + (2)(0.3) + (-1)(0.4)
$$

$$
z_0 = 0.2 + 0.6 - 0.4 = 0.4
$$

### Token 1: ` like`

$$
z_1 = (1)(0.2) + (2)(0.7) + (-1)(0.4)
$$

$$
z_1 = 0.2 + 1.4 - 0.4 = 1.2
$$

### Token 2: ` cats`

$$
z_2 = (1)(1.0) + (2)(1.8) + (-1)(0.4)
$$

$$
z_2 = 1.0 + 3.6 - 0.4 = 4.2
$$

### Token 3: ` pizza`

$$
z_3 = (1)(0.6) + (2)(1.8) + (-1)(0.4)
$$

$$
z_3 = 0.6 + 3.6 - 0.4 = 3.8
$$

### Token 4: ` dogs`

$$
z_4 = (1)(0.4) + (2)(1.5) + (-1)(0.4)
$$

$$
z_4 = 0.4 + 3.0 - 0.4 = 3.0
$$

### Token 5: ` coding`

$$
z_5 = (1)(0.5) + (2)(1.0) + (-1)(0.4)
$$

$$
z_5 = 0.5 + 2.0 - 0.4 = 2.1
$$

### Token 6: `!`

$$
z_6 = (1)(0.3) + (2)(0.3) + (-1)(0.4)
$$

$$
z_6 = 0.3 + 0.6 - 0.4 = 0.5
$$

### Token 7: `<eos>`

$$
z_7 = (1)(0.0) + (2)(0.1) + (-1)(0.4)
$$

$$
z_7 = 0.0 + 0.2 - 0.4 = -0.2
$$

The complete raw-logit vector is therefore:

$$
z = [0.4,\ 1.2,\ 4.2,\ 3.8,\ 3.0,\ 2.1,\ 0.5,\ -0.2]
$$

Its shape is `[1, 8]` in the toy example. The equivalent MiniMind shape is
`[1, 6400]`.

Logits are scores, not probabilities. They can be negative and do not need to
sum to one.

## 7. Sampling configuration

Use the following settings:

```text
do_sample = True
temperature = 0.85
repetition_penalty = 1.1
top_k = 4
top_p = 0.85
```

MiniMind applies these operations in exactly this order:

1. temperature
2. repetition penalty
3. top-k
4. top-p
5. final softmax
6. categorical sampling

Changing the order generally changes the final probabilities.

## 8. Temperature scaling

MiniMind divides every logit by the temperature:

$$
z_i^{(T)} = \frac{z_i}{0.85}
$$

The eight calculations are:

$$
\begin{aligned}
z_0^{(T)} &= 0.4 / 0.85 = 0.470588 \\
z_1^{(T)} &= 1.2 / 0.85 = 1.411765 \\
z_2^{(T)} &= 4.2 / 0.85 = 4.941176 \\
z_3^{(T)} &= 3.8 / 0.85 = 4.470588 \\
z_4^{(T)} &= 3.0 / 0.85 = 3.529412 \\
z_5^{(T)} &= 2.1 / 0.85 = 2.470588 \\
z_6^{(T)} &= 0.5 / 0.85 = 0.588235 \\
z_7^{(T)} &= -0.2 / 0.85 = -0.235294
\end{aligned}
$$

Thus:

$$
z^{(T)} = [0.470588,\ 1.411765,\ 4.941176,\ 4.470588,\
3.529412,\ 2.470588,\ 0.588235,\ -0.235294]
$$

A temperature below 1 increases the differences between logits, making the
final distribution sharper. A temperature above 1 reduces the differences.

## 9. Repetition penalty

The prompt already contains token IDs `0` and `1`:

```text
seen token IDs = {0, 1}
```

MiniMind uses this rule for each seen token score $s$:

$$
s' =
\begin{cases}
s / r & \text{if } s > 0 \\
s \cdot r & \text{if } s \le 0
\end{cases}
$$

where $r = 1.1$.

Both seen-token scores are positive:

$$
z_0^{(R)} = 0.470588 / 1.1 = 0.427807
$$

$$
z_1^{(R)} = 1.411765 / 1.1 = 1.283422
$$

Unseen token scores remain unchanged. The resulting vector is:

$$
z^{(R)} = [0.427807,\ 1.283422,\ 4.941176,\ 4.470588,\
3.529412,\ 2.470588,\ 0.588235,\ -0.235294]
$$

The sign-dependent rule matters. Multiplying a negative score by a number above
1 makes it more negative, which also discourages repetition.

## 10. Top-k filtering

`top_k = 4` keeps the four highest logits.

Sort the repetition-adjusted logits from highest to lowest:

| Rank | Token ID | Token | Logit |
|---:|---:|---|---:|
| 1 | 2 | ` cats` | 4.941176 |
| 2 | 3 | ` pizza` | 4.470588 |
| 3 | 4 | ` dogs` | 3.529412 |
| 4 | 5 | ` coding` | 2.470588 |
| 5 | 1 | ` like` | 1.283422 |
| 6 | 6 | `!` | 0.588235 |
| 7 | 0 | `I` | 0.427807 |
| 8 | 7 | `<eos>` | -0.235294 |

The fourth-highest value is the threshold:

$$
\text{top-k threshold} = 2.470588
$$

MiniMind replaces values strictly below this threshold with $-\infty$:

$$
z^{(K)} = [-\infty,\ -\infty,\ 4.941176,\ 4.470588,\
3.529412,\ 2.470588,\ -\infty,\ -\infty]
$$

A softmax assigns exactly zero probability to $-\infty$ entries.

The implementation uses a threshold rather than selecting exactly four indices.
If multiple tokens tie at the threshold, more than four tokens can survive.
There is no tie in this example.

## 11. Probabilities used to calculate top-p

MiniMind first computes softmax over the sorted top-k logits. To avoid large
exponentials, subtract the maximum logit, $4.941176$. Softmax is unchanged when
the same constant is subtracted from every finite logit.

The shifted finite logits are:

$$
[0,\ -0.470588,\ -1.411764,\ -2.470588]
$$

Exponentiating gives approximately:

$$
[e^0,\ e^{-0.470588},\ e^{-1.411764},\ e^{-2.470588}]
$$

$$
\approx [1.000000,\ 0.624635,\ 0.243712,\ 0.084536]
$$

The normalization denominator is:

$$
D_K = 1.000000 + 0.624635 + 0.243712 + 0.084536
$$

$$
D_K \approx 1.952883
$$

Using PyTorch's full-precision values, the sorted probabilities are:

$$
p^{(K)} = [0.512063,\ 0.319853,\ 0.124796,\ 0.043287]
$$

Their sum is 1, subject to displayed rounding:

$$
0.512063 + 0.319853 + 0.124796 + 0.043287 \approx 1.000000
$$

## 12. Top-p filtering

`top_p = 0.85` uses cumulative probability in descending-logit order:

| Rank | Token | Probability | Cumulative probability |
|---:|---|---:|---:|
| 1 | ` cats` | 0.512063 | 0.512063 |
| 2 | ` pizza` | 0.319853 | 0.831916 |
| 3 | ` dogs` | 0.124796 | 0.956713 |
| 4 | ` coding` | 0.043287 | 1.000000 |

The first cumulative value above `0.85` occurs at `dogs`:

$$
0.956713 > 0.85
$$

MiniMind initially creates this removal mask:

```text
[False, False, True, True]
```

It then shifts the mask one position to the right:

```text
before shift: [False, False, True,  True]
after shift:  [False, False, False, True]
```

This shift deliberately keeps the first token that crosses the threshold.
Therefore:

- `cats` remains
- `pizza` remains
- `dogs` remains because it is the first token that crosses `0.85`
- `coding` is removed

After scattering the sorted mask back to original vocabulary order, the logits
are:

$$
z^{(P)} = [-\infty,\ -\infty,\ 4.941176,\ 4.470588,\
3.529412,\ -\infty,\ -\infty,\ -\infty]
$$

Top-p filtering does not preserve the old probabilities. It removes tokens;
MiniMind then runs softmax again to renormalize the survivors.

## 13. Final softmax

Only tokens `2`, `3`, and `4` remain. Subtract the maximum finite logit:

$$
[4.941176,\ 4.470588,\ 3.529412] - 4.941176
$$

$$
= [0,\ -0.470588,\ -1.411764]
$$

Exponentiate:

$$
[e^0,\ e^{-0.470588},\ e^{-1.411764}]
\approx [1.000000,\ 0.624635,\ 0.243712]
$$

The new denominator is:

$$
D_P = 1.000000 + 0.624635 + 0.243712 \approx 1.868347
$$

The final PyTorch probabilities are:

| Token ID | Token | Final probability |
|---:|---|---:|
| 0 | `I` | 0.000000 |
| 1 | ` like` | 0.000000 |
| 2 | ` cats` | 0.535232 |
| 3 | ` pizza` | 0.334325 |
| 4 | ` dogs` | 0.130443 |
| 5 | ` coding` | 0.000000 |
| 6 | `!` | 0.000000 |
| 7 | `<eos>` | 0.000000 |

Check the sum:

$$
0.535232 + 0.334325 + 0.130443 = 1.000000
$$

## 14. Sampling one token

MiniMind calls `torch.multinomial` on the final probability vector. Sampling is
random, so the selected token is not determined solely by the probabilities.

For an auditable conceptual draw, take a categorical random value:

$$
u = 0.700000
$$

The cumulative final intervals are:

| Token | Probability interval |
|---|---|
| ` cats` | $[0, 0.535232)$ |
| ` pizza` | $[0.535232, 0.869557)$ |
| ` dogs` | $[0.869557, 1.000000]$ |

Because:

$$
0.535232 \le 0.700000 < 0.869557
$$

the illustrative draw selects:

```text
token ID = 3
token text = " pizza"
```

Thus:

```text
next_token = [[3]]
next_token shape = [1, 1]
```

A real `torch.multinomial` call uses PyTorch's random-number generator. A fixed
seed is required to reproduce a particular sampled result. Another valid run
could select `cats` or `dogs`.

## 15. Append the token

Before append:

```text
input_ids = [[0, 1]]
text      = "I like"
shape     = [1, 2]
```

Append `next_token = [[3]]` along the sequence dimension:

```text
input_ids = [[0, 1, 3]]
text      = "I like pizza"
shape     = [1, 3]
```

MiniMind then starts another loop iteration to predict the token after
`I like pizza`.

## 16. What the KV cache changes

Without a KV cache, the second iteration would process all three input tokens
again.

With `use_cache=True`, the first iteration stores each decoder block's keys and
values. For MiniMind's default grouped-query attention, one block's initial
cache has shape:

```text
K cache: [B, previous sequence length, 4 KV heads, 96]
V cache: [B, previous sequence length, 4 KV heads, 96]
```

After processing the two-token prompt:

```text
K cache shape = [1, 2, 4, 96]
V cache shape = [1, 2, 4, 96]
```

At the next iteration:

```python
past_len = 2
input_ids[:, past_len:] = [[3]]
```

Only the new `pizza` token enters the decoder, with shape `[1, 1]`. Its new key
and value are concatenated with the cached tensors:

```text
old cache: [1, 2, 4, 96]
new K/V:   [1, 1, 4, 96]
combined:  [1, 3, 4, 96]
```

The new query can attend to all three key/value positions, but the model avoids
recomputing keys and values for `I` and `like`.

The second iteration returns logits with shape `[1, 1, 6400]`, and MiniMind
again takes the final position, filters its `[1, 6400]` vector, selects one token,
and appends it.

## 17. Greedy decoding comparison

If `do_sample=False`, MiniMind does not apply temperature, top-k, or top-p. It
selects the maximum logit with `argmax` after any configured repetition penalty.

From the repetition-adjusted vector:

$$
\operatorname{argmax}(z^{(R)}) = 2
$$

Therefore greedy decoding selects:

```text
token ID = 2
token text = " cats"
```

Greedy decoding is deterministic for fixed model weights and inputs. Sampling
is not deterministic unless the random-number-generator state is controlled.

## 18. Mapping to MiniMind source

The relevant source operations are:

```python
outputs = self.forward(input_ids[:, past_len:], ...)
logits = outputs.logits[:, -1] / temperature if do_sample else outputs.logits[:, -1]
```

Then:

```python
# Repetition penalty
logits[i, seen] = torch.where(
    score > 0,
    score / repetition_penalty,
    score * repetition_penalty,
)
```

Then:

```python
# Top-k
logits[logits < torch.topk(logits, top_k)[0][..., -1, None]] = -float("inf")
```

Then:

```python
# Top-p
sorted_logits, sorted_indices = torch.sort(logits, descending=True)
mask = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1) > top_p
logits[mask.scatter(1, sorted_indices, F.pad(mask[..., :-1], (1, 0)))] = -float("inf")
```

Finally:

```python
next_token = torch.multinomial(
    torch.softmax(logits, dim=-1),
    num_samples=1,
) if do_sample else torch.argmax(logits, dim=-1, keepdim=True)

input_ids = torch.cat([input_ids, next_token], dim=-1)
```

These operations are implemented in
[`MiniMindForCausalLM.generate`](../model/model_minimind.py#L262-L291).

## 19. Runnable verification

The following script reproduces the filtering calculations above with the same
PyTorch operations used by MiniMind. The assertions fail if the final
probabilities or illustrative categorical selection differ from the documented
values.

```python
import torch
import torch.nn.functional as F

logits = torch.tensor(
    [[0.4, 1.2, 4.2, 3.8, 3.0, 2.1, 0.5, -0.2]],
    dtype=torch.float64,
)

# 1. Temperature
logits = logits / 0.85
temperature_scaled = logits.clone()

# 2. Repetition penalty for prompt token IDs 0 and 1
seen = torch.tensor([0, 1])
seen_scores = logits[0, seen]
logits[0, seen] = torch.where(
    seen_scores > 0,
    seen_scores / 1.1,
    seen_scores * 1.1,
)
repetition_adjusted = logits.clone()

# 3. Top-k
top_k = 4
top_k_threshold = torch.topk(logits, top_k)[0][..., -1, None]
logits[logits < top_k_threshold] = -float("inf")
top_k_logits = logits.clone()

# 4. Top-p, including MiniMind's one-position mask shift
top_p = 0.85
sorted_logits, sorted_indices = torch.sort(logits, descending=True)
sorted_probabilities = torch.softmax(sorted_logits, dim=-1)
cumulative_probabilities = torch.cumsum(sorted_probabilities, dim=-1)
mask = cumulative_probabilities > top_p
shifted_mask = F.pad(mask[..., :-1], (1, 0))
original_order_mask = mask.scatter(1, sorted_indices, shifted_mask)
logits[original_order_mask] = -float("inf")

# 5. Final normalized distribution
final_probabilities = torch.softmax(logits, dim=-1)
expected = torch.tensor(
    [[0.0, 0.0, 0.535232, 0.334325, 0.130443, 0.0, 0.0, 0.0]],
    dtype=torch.float64,
)
torch.testing.assert_close(final_probabilities, expected, atol=5e-6, rtol=0)
torch.testing.assert_close(
    final_probabilities.sum(),
    torch.tensor(1.0, dtype=torch.float64),
)

# 6. Reproduce the document's illustrative categorical draw u = 0.70.
# This inverse-CDF step explains the draw; MiniMind itself uses multinomial.
u = torch.tensor([[0.70]], dtype=torch.float64)
selected_token_id = torch.searchsorted(
    final_probabilities.cumsum(dim=-1),
    u,
).item()
assert selected_token_id == 3

print("temperature:", temperature_scaled)
print("repetition:", repetition_adjusted)
print("top-k threshold:", top_k_threshold)
print("top-k logits:", top_k_logits)
print("sorted probabilities:", sorted_probabilities)
print("cumulative probabilities:", cumulative_probabilities)
print("shifted top-p mask:", shifted_mask)
print("final probabilities:", final_probabilities)
print("probability sum:", final_probabilities.sum().item())
print("selected token ID for u=0.70:", selected_token_id)
```
