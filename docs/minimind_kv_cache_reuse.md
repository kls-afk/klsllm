# MiniMind KV Cache Reuse: Step by Step

This guide explains exactly how MiniMind reuses keys and values during autoregressive generation. It follows the implementation in [`model/model_minimind.py`](../model/model_minimind.py).

![MiniMind KV cache reuse during autoregressive generation](./minimind_kv_cache_reuse.svg)

## 1. The central idea

Suppose the prompt is:

```text
I like
```

The model processes both prompt tokens and predicts a new token, such as `pizza`. On the next generation step, the complete token history is:

```text
I like pizza
```

Without a KV cache, the model would process `I`, `like`, and `pizza` again through every decoder layer.

With a KV cache, MiniMind remembers the keys and values previously calculated for `I` and `like`. It processes only the new token `pizza`, calculates one new key and value, appends them to the cache, and uses the new query to attend to all three positions.

```text
old cache:       K(I), K(like)          V(I), V(like)
new calculation: K(pizza)               V(pizza)
updated cache:   K(I), K(like), K(pizza) and matching V rows
```

The cache avoids repeated projection and transformer-block computation for old tokens. It does not eliminate the need for the new query to compare itself with the previous keys.

## 2. MiniMind's relevant dimensions

For the default configuration:

| Symbol | Meaning | Value |
|---|---|---:|
| $B$ | Batch size | variable |
| $T$ | Number of cached token positions | variable |
| $H$ | Hidden size | 768 |
| $H_Q$ | Query heads | 8 |
| $H_{KV}$ | Key/value heads | 4 |
| $D$ | Head dimension | 96 |
| $L$ | Decoder layers | 8 |

MiniMind uses grouped-query attention. Eight query heads share four key/value heads, so each KV head serves two query heads:

$$
n_{\text{rep}}=\frac{H_Q}{H_{KV}}=\frac{8}{4}=2
$$

The compact cache for one layer has these shapes:

```text
K cache: [B, T, 4, 96]
V cache: [B, T, 4, 96]
```

Every decoder layer has its own independent K and V tensors. `past_key_values` is therefore a list of eight `(K, V)` tuples, not one cache shared by the whole model.

## 3. What is actually cached

Inside one attention layer, MiniMind first projects the hidden states:

```python
xq, xk, xv = self.q_proj(x), self.k_proj(x), self.v_proj(x)
```

The tensors are reshaped to:

```text
Q: [B, sequence, 8, 96]
K: [B, sequence, 4, 96]
V: [B, sequence, 4, 96]
```

MiniMind then:

1. Applies RMSNorm to Q and K.
2. Applies RoPE to Q and K.
3. Leaves V unrotated.
4. Stores the post-RoPE K and the projected V.

Conceptually:

```text
hidden states
├── Q projection -> Q RMSNorm -> RoPE -> current queries
├── K projection -> K RMSNorm -> RoPE -> cached keys
└── V projection ----------------------> cached values
```

The cache does not contain:

- queries;
- attention scores or probabilities;
- attention outputs;
- MLP outputs;
- token logits.

Queries are not cached because an old query produced an old token's output already. During the next step, only the new token needs a query. Old keys and values remain useful because the new query may attend to every previous token.

### Why previous K and V remain unchanged

The cache is valid because MiniMind is a **causal** decoder. At position $i$, causal attention can read only positions $0$ through $i$:

$$
h_i^{(l)} = F_l\left(h_0^{(l-1)},\ldots,h_i^{(l-1)}\right)
$$

It cannot read a future position such as $i+1$. Therefore, appending a new token at position $T$ cannot change the hidden states already calculated for positions $0$ through $T-1$.

This remains true through every layer:

1. At the model input, an old token keeps the same token embedding and absolute RoPE position.
2. Assume the old hidden states entering layer $l$ are unchanged.
3. Causal attention for old position $i$ still sees exactly the same positions $0\ldots i$ with the same values. The new position $T$ is masked from it.
4. RMSNorm computes its mean over dimension `-1`, the hidden dimension, not over the sequence dimension. The MLP's linear layers and activation also operate independently on each token row. Adding another sequence row therefore does not change an old row.
5. Residual addition combines unchanged old-row values, so the old output of layer $l$ is unchanged.

By induction, every old hidden state is unchanged in every decoder layer. Let $x_i^{(l)}$ be the already block-normalized attention input at layer $l$. MiniMind applies a learned K projection, K-specific RMSNorm, and RoPE to form the key. It applies the learned V projection without K normalization or RoPE to form the value:

$$
k_i^{(l)}=\operatorname{RoPE}_i\left(\operatorname{KNorm}\left(W_K^{(l)}x_i^{(l)}\right)\right)
$$

$$
v_i^{(l)}=W_V^{(l)}x_i^{(l)}
$$

The weights, input hidden state, and RoPE position are unchanged, so $k_i^{(l)}$ and $v_i^{(l)}$ are unchanged. Recomputing them would repeat the same calculation.

The source conditions that make this argument hold are:

```text
self.is_causal = True
manual attention masks future scores with an upper-triangular -infinity mask
flash attention receives is_causal=True
RMSNorm reduces only over the final hidden dimension with mean(-1)
attention dropout is 0.0 when self.training is False
```

Inference should therefore run the model in evaluation mode as well as under `torch.inference_mode()`. `inference_mode()` disables gradient recording, while `model.eval()` disables dropout; they serve different purposes.

For example, after prefill:

```text
tokens:          [I, like]
layer 3 cache:   [K3(I), K3(like)] and [V3(I), V3(like)]
```

After appending `pizza`, layer 3 receives only the new row. The new token may attend backward to `I` and `like`, but those old tokens cannot attend forward to `pizza`:

```text
unchanged rows:  K3(I), K3(like), V3(I), V3(like)
new rows:        K3(pizza), V3(pizza)
updated cache:   old rows + new row
```

### When the cache must be rebuilt

This guarantee depends on keeping the prefix and inference conditions unchanged. Discard or rebuild the cache when:

- any earlier token ID changes, is inserted, or is removed;
- the attention mask for cached positions changes;
- cached tokens receive different absolute position or RoPE indices;
- model weights, loaded checkpoints, or LoRA adapters change;
- a cache from one batch item or conversation is used for another;
- inference is run with stochastic training behavior such as dropout enabled.

Appending tokens at the end in deterministic evaluation mode is the reuse-safe case.

## 4. Step 1: Prefill the prompt

Let the prompt contain two tokens:

```text
input_ids = [[I, like]]
shape     = [1, 2]
```

At the beginning:

```text
past_key_values = None
past_len        = 0
```

The generation loop passes all prompt IDs into the model:

```python
input_ids[:, past_len:]  # input_ids[:, 0:]
```

For each decoder layer, the prompt produces:

```text
Q_prompt: [1, 2, 8, 96]
K_prompt: [1, 2, 4, 96]
V_prompt: [1, 2, 4, 96]
```

The prompt Q and K receive RoPE positions 0 and 1. The attention layer saves:

```python
past_kv = (xk, xv) if use_cache else None
```

For each layer:

```text
K cache after prefill: [1, 2, 4, 96]
V cache after prefill: [1, 2, 4, 96]
```

The model returns eight such tuples in `past_key_values`. The final prompt position produces logits, and generation selects a new token. Assume it selects `pizza`.

## 5. Step 2: Append the generated token ID

Generation appends the selected token to the full ID history:

```text
input_ids = [[I, like, pizza]]
shape     = [1, 3]
```

The full token history is retained because it is needed for output, repetition penalties, stopping rules, and subsequent generation bookkeeping. However, the entire history is not sent through the transformer again.

MiniMind obtains the cached length from layer 0:

```python
past_len = past_key_values[0][0].shape[1]
```

Here:

```text
past_len = 2
```

It slices the input IDs:

```python
input_ids[:, past_len:]
```

Therefore:

```text
full history:     [[I, like, pizza]]  shape [1, 3]
model input now:  [[pizza]]           shape [1, 1]
```

This slice is the operation that prevents MiniMind from recomputing the old prompt token rows.

## 6. Step 3: Use the correct RoPE position

The new token is the only token entering the model, but it is not at position 0. Its absolute position is 2.

MiniMind calculates:

```python
start_pos = past_key_values[0][0].shape[1]
```

and slices the precomputed RoPE tensors:

```python
position_embeddings = (
    self.freqs_cos[start_pos:start_pos + seq_length],
    self.freqs_sin[start_pos:start_pos + seq_length],
)
```

For this step:

```text
start_pos = 2
seq_length = 1
RoPE slice = position 2 only
```

The old cached keys have already been rotated at positions 0 and 1. They must not be rotated again. Only the new Q and K are rotated at position 2.

This preserves the correct relative-position relationships when the new query is compared with old keys.

## 7. Step 4: Compute only the new Q, K, and V

For `pizza`, each layer computes:

```text
Q_new: [1, 1, 8, 96]
K_new: [1, 1, 4, 96]
V_new: [1, 1, 4, 96]
```

The computation is performed once for the new token in each layer. MiniMind does not recompute the Q, K, V, attention output, or MLP output for `I` and `like`.

## 8. Step 5: Append new K and V to the cache

The attention layer receives the old tuple for its own layer:

```text
past_key_value[0] = old K cache [1, 2, 4, 96]
past_key_value[1] = old V cache [1, 2, 4, 96]
```

It concatenates along dimension 1, the sequence dimension:

```python
xk = torch.cat([past_key_value[0], xk], dim=1)
xv = torch.cat([past_key_value[1], xv], dim=1)
```

The result is:

```text
K_all: [1, 3, 4, 96]
V_all: [1, 3, 4, 96]
```

Token-position correspondence is preserved:

```text
sequence row:    0       1        2
token:           I       like     pizza
K cache row:     K_I     K_like   K_pizza
V cache row:     V_I     V_like   V_pizza
```

If `use_cache=True`, this concatenated pair becomes the new cache returned for that layer.

## 9. Step 6: Temporarily expand K/V for grouped-query attention

The stored cache has four KV heads. Attention has eight query heads. MiniMind temporarily repeats each K/V head twice:

```python
repeat_kv(xk, self.n_rep)
repeat_kv(xv, self.n_rep)
```

Before transposition:

```text
Q_new:          [1, 1, 8, 96]
K_all repeated: [1, 3, 8, 96]
V_all repeated: [1, 3, 8, 96]
```

After transposition for attention:

```text
Q_new: [1, 8, 1, 96]
K_all: [1, 8, 3, 96]
V_all: [1, 8, 3, 96]
```

The repeated eight-head tensors are used only for the attention calculation. The returned cache remains compact at four heads.

## 10. Step 7: The new query reads the complete history

Attention scores are:

$$
S=\frac{Q_{\text{new}}K_{\text{all}}^T}{\sqrt{96}}
$$

The shapes are:

```text
Q_new:        [1, 8, 1, 96]
K_all^T:      [1, 8, 96, 3]
scores:       [1, 8, 1, 3]
```

For every query head, the one new query produces three scores:

```text
score against I
score against like
score against pizza
```

After softmax, the probabilities weight all cached values:

$$
O_{\text{new}}=\operatorname{softmax}(S)V_{\text{all}}
$$

The result has one sequence row because only the new token needs a new output:

```text
attention output: [1, 8, 1, 96]
```

After concatenating heads and applying the O projection:

```text
layer attention output: [1, 1, 768]
```

The residual and MLP also process only this one new row.

## 11. Step 8: Return the updated cache and repeat

After all eight layers, the model returns:

```text
logits:          [1, 1, 6400]
past_key_values: 8 updated (K, V) tuples
```

Generation selects another token, appends it to `input_ids`, and assigns:

```python
past_key_values = outputs.past_key_values
```

Suppose the next token is `.`. The next iteration has:

```text
full IDs:        [I, like, pizza, .]  shape [1, 4]
past_len:        3
model input:     [.]                  shape [1, 1]
old cache:       [1, 3, 4, 96]
new K/V row:     [1, 1, 4, 96]
updated cache:   [1, 4, 4, 96]
attention scores:[1, 8, 1, 4]
```

The pattern repeats until EOS or the generation limit.

## 12. Complete generation timeline

| Model call | Full `input_ids` length | Cached length entering call | Token rows processed | Cache length returned |
|---:|---:|---:|---:|---:|
| Prefill | 2 | 0 | 2 | 2 |
| Decode 1 | 3 | 2 | 1 | 3 |
| Decode 2 | 4 | 3 | 1 | 4 |
| Decode 3 | 5 | 4 | 1 | 5 |

Only the prefill call processes multiple rows. Every normal decode call processes one newly appended token row.

## 13. What computation the cache saves

Assume a prompt of length $T$ and $G$ generated tokens.

Without a cache, the model processes this many token rows through projections, residuals, and MLPs:

$$
T+(T+1)+(T+2)+\cdots+(T+G-1)
$$

With a cache, it processes:

$$
T+G
$$

The first $T$ rows are the prompt prefill, followed by one row for each generated token.

However, KV caching does not make each decode step constant-time. At generated step $i$, the new query still compares against approximately $T+i$ keys. Attention score calculation and cache memory therefore grow with context length.

The cache trades memory for reduced recomputation:

```text
saved:     old-token Q/K/V projections, attention outputs, MLPs, and block work
not saved: new-query comparison with every cached key and value
cost:      K/V memory grows by one row per generated token per layer
```

## 14. Cache memory calculation

For one layer, MiniMind stores K and V:

$$
2\times B\times T\times H_{KV}\times D
$$

Using the defaults:

$$
2\times B\times T\times4\times96=768BT\ \text{elements per layer}
$$

Across eight layers:

$$
8\times768BT=6144BT\ \text{elements}
$$

With BF16 or FP16 at two bytes per element:

$$
6144BT\times2=12288BT\ \text{bytes}
$$

That is approximately 12 KiB per cached token per batch item. For batch size 1 and 2048 cached positions:

$$
12288\times2048=25{,}165{,}824\ \text{bytes}=24\ \text{MiB}
$$

This estimate covers K and V tensors only. Runtime allocations and temporary repeated tensors can require additional memory.

## 15. Attention masks with a cache

Although only one new token enters the transformer, the attention mask describes the complete key sequence:

```text
new query length: 1
key/value length: T + 1
attention mask:   [B, T + 1]
```

MiniMind broadcasts the mask over heads and query positions. This is especially important when a batch contains padding.

For one-token decoding, all cached positions are in the past or at the current position. There are no future cached positions, so the new query may attend to every valid cached key.

## 16. Why training normally does not use this cache

During teacher-forced training, all sequence positions are processed together. Parallel computation of the full sequence is more efficient than running a one-token generation loop, and gradients must connect across the complete forward graph.

KV caching is primarily an inference optimization:

```text
training:  process [B, T] in parallel, usually use_cache=False
inference: prefill [B, T], then repeatedly process [B, 1], use_cache=True
```

## 17. What happens when `use_cache=False`

Inside attention:

```python
past_kv = (xk, xv) if use_cache else None
```

When generation disables caching, it does not retain `outputs.past_key_values`. On the next iteration, `past_len` returns to zero and the complete growing `input_ids` tensor is processed again.

The generated text can be the same, apart from sampling randomness and numerical details. The difference is computational reuse and memory consumption.

## 18. Source mapping

The key implementation points are:

1. Q/K/V projection and reshape: [`Attention.forward`](../model/model_minimind.py#L111)
2. RoPE before cache concatenation: [`Attention.forward`](../model/model_minimind.py#L119)
3. Append old and new K/V: [`Attention.forward`](../model/model_minimind.py#L121-L122)
4. Save compact K/V before repetition: [`Attention.forward`](../model/model_minimind.py#L123-L124)
5. Determine `start_pos` from cached length: [`MiniMindModel.forward`](../model/model_minimind.py#L218)
6. Pass one cache tuple to each layer: [`MiniMindModel.forward`](../model/model_minimind.py#L226-L230)
7. Slice out already cached token IDs: [`generate`](../model/model_minimind.py#L271)
8. Feed the returned cache into the next iteration: [`generate`](../model/model_minimind.py#L286)

For a small numerical attention example, see [`rope_kv_cache_attention_example.md`](./rope_kv_cache_attention_example.md). For the complete next-token generation calculation, see [`next_token_inference_calculation.md`](./next_token_inference_calculation.md).

## 19. Summary

MiniMind's KV-cache lifecycle is:

```text
prefill prompt
    -> cache post-RoPE K and projected V in every layer
    -> sample one token
    -> slice input_ids to only the uncached token
    -> compute its Q, K, and V at the correct absolute RoPE position
    -> append K and V to each layer's cache
    -> let the new Q attend to the complete cached history
    -> return the enlarged cache
    -> repeat
```

The key distinction is simple: previous tokens keep contributing as cached keys and values, but they no longer pass through the entire model again.