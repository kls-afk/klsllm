# MiniMind 64M Training Process

This document explains how the default dense MiniMind model is pretrained, from raw text to an updated checkpoint. It follows the implementation in:

- [`dataset/lm_dataset.py`](../dataset/lm_dataset.py)
- [`model/model_minimind.py`](../model/model_minimind.py)
- [`trainer/train_pretrain.py`](../trainer/train_pretrain.py)
- [`trainer/trainer_utils.py`](../trainer/trainer_utils.py)

The architecture discussed below is the default 63,912,192-parameter model:

![MiniMind 64M architecture](./minimind_64m_architecture.svg)

## 1. What pretraining is trying to learn

MiniMind is a causal language model. Given all tokens seen so far, it predicts the next token.

For a token sequence

```text
[BOS, token_1, token_2, EOS]
```

the training pairs are:

```text
Input context             Desired next token
[BOS]                  -> token_1
[BOS, token_1]         -> token_2
[BOS, token_1, token_2] -> EOS
```

The model performs all of these predictions in parallel during one forward pass. Causal attention prevents a position from looking at tokens to its right, so it cannot see the answer it is supposed to predict.

Training repeatedly performs this cycle:

```text
raw text
  -> token IDs
  -> padded batch
  -> embeddings
  -> 8 decoder blocks
  -> 6,400 next-token scores per position
  -> cross-entropy loss
  -> gradients
  -> AdamW parameter update
  -> checkpoint
```

## 2. Default training and model configuration

The default pretraining command constructs this model:

| Setting | Default | Meaning |
|---|---:|---|
| Vocabulary size | 6,400 | Number of possible token IDs and output classes |
| Hidden size | 768 | Width of every token representation |
| Decoder blocks | 8 | Number of repeated Transformer blocks |
| Query heads | 8 | Number of attention query heads |
| Key/value heads | 4 | GQA key/value heads shared by query heads |
| Head dimension | 96 | $768 / 8$ dimensions per query head |
| MLP intermediate size | 2,432 | Width of the gated feed-forward layer |
| Maximum training length | 340 | Token positions in each default sample |
| Batch size | 32 | Samples processed by each GPU per micro-step |
| Gradient accumulation | 8 | Micro-steps combined before an optimizer update |
| Epochs | 2 | Full passes through the dataset |
| Initial learning rate | $5\times10^{-4}$ | Peak AdamW learning rate when warmup is disabled |
| Gradient clipping | 1.0 | Maximum global gradient norm |
| Dropout | 0.0 | No dropout by default |

The exact parameter count is:

```text
Token embedding (also the tied LM head)       4,915,200
8 decoder blocks                            58,996,224
Final RMSNorm                                      768
                                               ----------
Total                                        63,912,192
```

## 3. Startup and reproducibility

The training program first initializes the process environment.

### Single GPU

When `RANK` is not present in the environment, `init_distributed_mode()` returns without creating a distributed process group. The default device is `cuda:0` when CUDA is available.

### Multiple GPUs

When launched through `torchrun`, each process receives a global `RANK` and a `LOCAL_RANK`. MiniMind:

1. Initializes an NCCL process group.
2. assigns one process to `cuda:LOCAL_RANK`;
3. creates one model replica per GPU;
4. wraps the model in `DistributedDataParallel` (DDP).

For two GPUs, a typical launch is:

```bash
torchrun --standalone --nproc_per_node=2 trainer/train_pretrain.py
```

The initial random seed is `seed + rank`, so different ranks do not begin with identical random streams. At each epoch, the dataset sampler is also advanced with `set_epoch(epoch)` so each rank receives a deterministic but different partition.

The default `seed=42` improves repeatability, although exact bitwise reproduction can still depend on the PyTorch, CUDA, and GPU versions.

## 4. Tokenizing one concrete sample

`PretrainDataset` calls the tokenizer with `add_special_tokens=False`, truncates the text to `max_length - 2`, and explicitly adds BOS and EOS.

The repository tokenizer encodes this text as:

```text
Text:        "python"
Token IDs:   [1349]
Tokens:      ["python"]
```

MiniMind then adds:

```text
BOS = 1, representing <|im_start|>
EOS = 2, representing <|im_end|>
PAD = 0, representing <|endoftext|>
```

For an illustrative `max_length=6`, the dataset creates:

```text
Before padding: [1, 1349, 2]
After padding:  [1, 1349, 2, 0, 0, 0]
```

It copies `input_ids` to `labels`, then replaces PAD targets with `-100`:

```text
input_ids = [   1, 1349,    2,    0,    0,    0]
labels    = [   1, 1349,    2, -100, -100, -100]
```

PyTorch cross-entropy ignores targets equal to `-100`. Padding therefore occupies tensor space but contributes no direct loss.

Why reserve two positions with `max_length - 2`? One position is needed for BOS and one for EOS. Without that reservation, adding the boundary tokens could make the sequence longer than the configured maximum.

## 5. Building a batch

The `DataLoader` groups samples into a batch. With the defaults, the shapes are:

```text
input_ids: [32, 340]
labels:    [32, 340]
```

Here:

- `32` is the per-GPU batch size.
- `340` is the fixed sequence length after padding.
- Each element is an integer token ID.

The tensors are copied to the selected GPU before the forward pass. `pin_memory=True` lets CUDA use faster page-locked host-to-device transfers when the platform supports them.

The pretraining call does not provide an `attention_mask`. Since padding is on the right, real tokens cannot attend to future padding under the causal mask. Outputs at padded positions may attend to earlier tokens, but their target labels are `-100`, so those positions are excluded from the loss.

## 6. Token embedding

The model begins with this learned table:

```python
nn.Embedding(vocab_size=6400, embedding_dim=768)
```

It contains one 768-dimensional vector for every token ID. Looking up the batch transforms:

```text
[B, T] -> [B, T, 768]
```

For the default batch:

```text
[32, 340] -> [32, 340, 768]
```

Initially these vectors are random. Training changes them so tokens used in similar contexts acquire useful internal representations.

The embedding matrix has:

$$
6400\times768=4,915,200
$$

learned parameters. It is shared with the final language-model head, so the output layer does not add another 4,915,200 parameters.

## 7. One decoder block

The embedded tensor passes through eight identical decoder-block structures with separate learned weights. Each block contains a pre-normalized attention sublayer and a pre-normalized feed-forward sublayer.

### 7.1 RMSNorm before attention

For a 768-dimensional token vector $x$, RMSNorm computes:

$$
\operatorname{RMSNorm}(x)=w\odot\frac{x}{\sqrt{\operatorname{mean}(x^2)+\epsilon}}
$$

where $w$ is a learned 768-dimensional scale vector and $\epsilon=10^{-6}$ prevents division by zero.

Unlike LayerNorm, RMSNorm does not subtract the mean. It controls the magnitude of the activations before they enter attention, which generally makes optimization more stable.

The calculation is performed in float32 for numerical stability and converted back to the input dtype afterward.

### 7.2 Q, K, and V projections

Three learned linear projections create queries, keys, and values:

```text
Input: [B, T, 768]

Q projection: 768 -> 8 x 96 = 768
K projection: 768 -> 4 x 96 = 384
V projection: 768 -> 4 x 96 = 384
```

After reshaping:

```text
Q: [B, T, 8, 96]
K: [B, T, 4, 96]
V: [B, T, 4, 96]
```

MiniMind uses grouped-query attention (GQA). Four K/V heads serve eight query heads, so each K/V head is shared by two query heads:

```text
Q heads 0 and 1 use K/V head 0
Q heads 2 and 3 use K/V head 1
Q heads 4 and 5 use K/V head 2
Q heads 6 and 7 use K/V head 3
```

This reduces K/V weights and inference cache memory compared with using eight independent K/V heads.

### 7.3 Q/K normalization and RoPE

Each 96-dimensional Q and K head receives another RMSNorm. The same learned 96-element scale is reused across all heads of that type.

Rotary positional embeddings (RoPE) then rotate pairs of Q and K coordinates by position-dependent angles. RoPE adds sequence-position information without learned position embeddings.

Conceptually, two tokens with identical content vectors receive different rotated Q/K vectors when they occur at positions 5 and 50. Their attention score can therefore depend on both content and relative position.

RoPE has no trained parameters. Its sine and cosine tables are precomputed from `rope_theta=1,000,000` up to `max_position_embeddings=32,768`.

### 7.4 Causal grouped-query attention

The four K/V heads are repeated twice to line up with the eight query heads. The tensors are transposed to:

```text
Q: [B, 8, T, 96]
K: [B, 8, T, 96]
V: [B, 8, T, 96]
```

Attention computes:

$$
\operatorname{Attention}(Q,K,V)=\operatorname{softmax}\left(\frac{QK^T}{\sqrt{96}}+M\right)V
$$

where $M$ is the causal mask. Entries above the diagonal are negative infinity, so token position $t$ can attend only to positions $0$ through $t$.

For a four-token sequence, the allowed attention pattern is:

```text
Query position 0: [allowed, blocked, blocked, blocked]
Query position 1: [allowed, allowed, blocked, blocked]
Query position 2: [allowed, allowed, allowed, blocked]
Query position 3: [allowed, allowed, allowed, allowed]
```

When available and compatible with the input, MiniMind calls PyTorch's `scaled_dot_product_attention`. PyTorch may select a Flash Attention or another optimized kernel. Otherwise MiniMind executes the matrix multiplication, mask, softmax, and value aggregation explicitly. Both paths implement the same attention operation.

The eight 96-dimensional results are concatenated back to 768 dimensions and passed through the output projection:

```text
[B, T, 8, 96] -> [B, T, 768] -> O projection -> [B, T, 768]
```

### 7.5 First residual connection

The attention output is added to the block input:

$$
h_{attn}=h_{input}+\operatorname{Attention}(\operatorname{RMSNorm}(h_{input}))
$$

The residual path gives information and gradients a direct route through deep layers. A block can learn a correction to its input instead of recreating the full representation.

### 7.6 RMSNorm and SwiGLU feed-forward network

The attention result is normalized and sent into three bias-free linear projections:

```text
gate_proj: 768 -> 2,432
up_proj:   768 -> 2,432
down_proj: 2,432 -> 768
```

The calculation is:

$$
\operatorname{MLP}(x)=W_{down}\left(\operatorname{SiLU}(W_{gate}x)\odot W_{up}x\right)
$$

This is a SwiGLU-style gated MLP. `SiLU(gate_proj(x))` controls how much of each component from `up_proj(x)` passes through.

For one intermediate component, an illustrative calculation is:

```text
gate projection value = 1.2
SiLU(1.2)             = approximately 0.922
up projection value   = -0.5
gated value            = 0.922 x -0.5 = -0.461
```

The down projection mixes all 2,432 gated values back into the 768-dimensional residual stream.

### 7.7 Second residual connection

The MLP output is added to its input:

$$
h_{out}=h_{attn}+\operatorname{MLP}(\operatorname{RMSNorm}(h_{attn}))
$$

The result remains `[B, T, 768]` and becomes the input to the next decoder block. This complete process repeats eight times using different learned weights in every block.

## 8. Final norm and language-model head

After block 8, one final RMSNorm produces the final hidden states. The language-model head projects every 768-dimensional state to 6,400 logits:

```text
[B, T, 768] -> [B, T, 6400]
```

A logit is an unnormalized score. For one position, softmax converts all 6,400 logits into a probability distribution whose values sum to one.

Because the LM-head weight is tied to the input embedding, the model uses the same matrix to:

1. map a token ID into a hidden vector at the input; and
2. compare a hidden vector against every vocabulary token at the output.

Weight tying saves parameters and encourages compatible input/output token representations.

## 9. Shifting logits and labels

The model predicts the token one position ahead. It aligns logits and labels as follows:

```python
x = logits[..., :-1, :]
y = labels[..., 1:]
```

Using the earlier `python` example:

```text
input_ids: [1,    1349, 2,    0,    0,    0]
labels:    [1,    1349, 2, -100, -100, -100]

Prediction made at token 1 (BOS)    -> target 1349 ("python")
Prediction made at token 1349       -> target 2 (EOS)
Prediction made at token 2 (EOS)    -> target -100 (ignored)
Remaining padding targets           -> -100 (ignored)
```

This shift is the core of next-token training. No separate target dataset is required; the input sequence supplies its own targets one position later.

## 10. Cross-entropy loss

For each non-ignored target, cross-entropy measures the negative log-probability assigned to the correct next token:

$$
L=-\log p(\text{correct token})
$$

Concrete examples using the natural logarithm:

```text
Correct-token probability 0.10 -> loss 2.3026
Correct-token probability 0.50 -> loss 0.6931
Correct-token probability 0.80 -> loss 0.2231
Correct-token probability 0.99 -> loss 0.0101
```

The reported logits loss is the mean over all valid target positions in the batch. Lower loss means the model assigned more probability to the actual next tokens.

For the default dense model, `aux_loss` is zero. When MoE is enabled, an additional router-balancing loss encourages tokens to use experts more evenly:

```python
loss = res.loss + res.aux_loss
```

## 11. Mixed-precision forward pass

CUDA training runs the forward pass inside autocast:

```python
with autocast_ctx:
    res = model(input_ids, labels=labels)
```

Autocast uses lower-precision operations where appropriate to reduce memory use and improve GPU throughput while retaining higher precision for sensitive operations.

The requested default is BF16. On a GPU without native BF16 support, such as a Tesla T4, `resolve_dtype()` changes it to FP16.

FP16 uses `GradScaler` because very small gradients can underflow to zero. The scaler temporarily multiplies the loss before backpropagation, then unscales the gradients before clipping and the optimizer update. If overflow is detected, it can skip the unsafe update and adjust its scale.

BF16 has a larger exponent range and therefore does not use `GradScaler` in this script.

## 12. Backpropagation and gradient accumulation

The loss is divided by `accumulation_steps` before backpropagation:

```python
loss = loss / 8
scaler.scale(loss).backward()
```

Dividing is important. Eight accumulated gradients should approximate the gradient of one larger batch, not a gradient eight times larger.

With one GPU:

```text
Micro-step 1: 32 samples -> backward -> keep gradients
Micro-step 2: 32 samples -> backward -> add gradients
...
Micro-step 8: 32 samples -> backward -> add gradients
Optimizer update: parameters change once using 256 samples
```

The default effective sample batch per optimizer update is:

$$
32\text{ samples/GPU}\times8\text{ accumulation steps}\times\text{world size}
$$

Therefore:

```text
1 GPU: 32 x 8 x 1 = 256 samples/update
2 GPUs: 32 x 8 x 2 = 512 samples/update
```

At the maximum length, one GPU processes up to:

$$
32\times340\times8=87,040
$$

token positions per optimizer update. With two GPUs, the global maximum is 174,080 positions. Actual useful target counts are lower when samples contain padding.

In logs and checkpoints, `step` counts DataLoader batches, meaning micro-steps, not optimizer updates. At micro-step 8, the first optimizer update occurs; at micro-step 16, the second occurs, and so on.

In DDP, gradients are synchronized across ranks during each backward call. The code does not use DDP's `no_sync()` during accumulation, so synchronization occurs on every micro-step. This is mathematically correct, though synchronizing only on the final accumulation micro-step could reduce communication overhead.

## 13. Gradient clipping

Before an optimizer update, MiniMind unscales FP16 gradients and clips their global norm:

```python
scaler.unscale_(optimizer)
torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
```

If the combined gradient norm is 5.0, clipping to 1.0 scales all gradients by approximately:

$$
\frac{1}{5}=0.2
$$

Their directions relative to each other are preserved, but the update magnitude is limited. This protects training from occasional gradient spikes.

## 14. AdamW update

Every eighth micro-step, AdamW changes the parameters:

```python
scaler.step(optimizer)
scaler.update()
optimizer.zero_grad(set_to_none=True)
```

For each parameter, AdamW maintains moving averages of:

- the gradient, which estimates its direction;
- the squared gradient, which estimates its recent scale.

It uses these statistics to give each parameter an adaptive update. Decoupled weight decay gently shrinks weights independently of the gradient update. Afterward, gradients are set to `None`, which releases their buffers for efficient reuse on the next accumulation cycle.

Only trainable tensors are updated. Token IDs, labels, RoPE sine/cosine buffers, and the tokenizer are not learned by this optimizer.

## 15. Learning-rate schedule

`get_lr()` optionally applies linear warmup, followed by cosine decay. With the default `warmup_ratio=0`, warmup is disabled.

After warmup, the schedule is:

$$
\operatorname{lr}(s)=\operatorname{base\_lr}\left[0.1+0.45\left(1+\cos(\theta_s)\right)\right]
$$

This begins near the base learning rate and decays smoothly toward 10% of it:

```text
Beginning: approximately 0.000500
Middle:    approximately 0.000275
End:       approximately 0.000050
```

Why decay the learning rate? Early training needs larger changes to learn broad structure. Later training benefits from smaller changes that refine the model without repeatedly overshooting a good solution.

The scheduler is evaluated on every micro-step, even though parameters change only on accumulation boundaries.

## 16. Logging and interpreting a training line

A typical log line has this structure:

```text
Epoch:[1/2](800/40000), loss: 4.1200, logits_loss: 4.1200,
aux_loss: 0.0000, lr: 0.00049950, epoch_time: 120.0min
```

Interpretation:

- `Epoch:[1/2]`: first of two passes through the dataset.
- `800/40000`: micro-step 800 of 40,000 in this epoch.
- `loss`: unscaled total loss; the division by accumulation steps is undone for logging.
- `logits_loss`: next-token cross-entropy component.
- `aux_loss`: MoE router loss, zero for the dense model.
- `lr`: current learning rate.
- `epoch_time`: estimated minutes remaining in the current epoch.

At accumulation 8, step 800 corresponds to approximately 100 optimizer updates in that epoch.

Loss is noisy from batch to batch. The meaningful signal is its trend over many logs and its behavior on held-out evaluation data, not whether every new line is lower than the previous one.

## 17. Checkpoints

At each `save_interval` and at the final step of an epoch, the main process writes two forms of checkpoint.

### Weights-only checkpoint

Default files:

```text
out/pretrain_768.pth
checkpoints/pretrain_768.pth
```

Both contain the model state dictionary converted to FP16 on the CPU. They are suitable for loading model weights, evaluation, SFT initialization, or inference. They do not record the optimizer state or exact training position. The `out/` file is written directly by `train_epoch`; `lm_checkpoint()` writes the second copy under `checkpoints/` through a temporary file.

### Resume checkpoint

Example:

```text
checkpoints/pretrain_768_resume.pth
```

It contains:

```text
model weights
optimizer state
GradScaler state when applicable
epoch
micro-step
world size
experiment tracking ID when applicable
```

The optimizer state matters because AdamW's moving averages contain training history. Loading only model weights and creating a fresh optimizer is not an exact continuation.

The weights-only and resume files produced by `lm_checkpoint()` are first written to temporary paths and then atomically replaced. This reduces the chance that interruption leaves a partially written file under `checkpoints/`. The separate `out/` weights file does not use this temporary-file replacement path.

## 18. Resuming interrupted training

With `--from_resume 1`, MiniMind searches for the resume checkpoint matching the model size and dense/MoE mode.

It restores:

1. model parameters;
2. AdamW state;
3. FP16 scaler state;
4. epoch number;
5. completed micro-step count.

`SkipBatchSampler` then skips the batches already completed in the resumed epoch. If step 12,000 was saved, training starts from step 12,001 rather than replaying the first 12,000 batches.

If the DDP world size changes, the checkpoint utility rescales the saved step using:

$$
\text{new step}=\frac{\text{old step}\times\text{saved world size}}{\text{current world size}}
$$

This attempts to preserve the approximate number of samples already consumed. For the safest exact continuation, keep world size, per-GPU batch size, accumulation steps, dataset, and model configuration unchanged.

## 19. What DDP changes and what it does not change

DDP does not train independent final models and merge them afterward. Every GPU starts with the same model parameters. During backpropagation, DDP averages corresponding gradients across processes, so all model replicas apply equivalent updates and remain synchronized.

For two GPUs:

```text
GPU 0: forward on local batch A -> local gradients A
GPU 1: forward on local batch B -> local gradients B
                    |
                    v
       NCCL all-reduce averages A and B
                    |
                    v
Both replicas apply the same averaged update
```

Only the main process prints normal logs and saves checkpoints, preventing duplicate output files.

DDP increases the global batch size unless the per-GPU batch size or accumulation count is reduced. That can change optimization behavior even when it makes each epoch faster.

## 20. One optimizer update from end to end

With the default one-GPU settings, one parameter update is:

1. Load 32 raw text samples.
2. Tokenize, add BOS/EOS, truncate, and right-pad each to 340 positions.
3. Copy `[32, 340]` input and label tensors to the GPU.
4. Look up embeddings to produce `[32, 340, 768]`.
5. Run all 8 decoder blocks.
6. Produce logits with shape `[32, 340, 6400]`.
7. Shift logits left and labels right for next-token prediction.
8. Compute mean cross-entropy over targets that are not `-100`.
9. Divide the loss by 8 and backpropagate.
10. Repeat steps 1-9 for eight micro-batches, accumulating gradients from 256 samples.
11. Unscale FP16 gradients if needed.
12. Clip the global gradient norm to 1.0.
13. Apply one AdamW update at the scheduled learning rate.
14. Clear gradients.
15. Log or save if the current micro-step reaches the configured interval.

This cycle repeats until every batch in both epochs has been processed.

## 21. How pretraining differs from SFT

The architecture and next-token loss remain largely the same during supervised fine-tuning, but target construction changes.

Pretraining learns from general text and calculates loss for nearly every non-padding next token. SFT formats conversations using the tokenizer's chat template and sets non-assistant labels to `-100`. Consequently, the model sees the system and user messages as context but is optimized specifically on assistant responses.

In short:

```text
Pretraining: learn language and broad knowledge from all text tokens
SFT:         learn how an assistant should respond in formatted conversations
```

## 22. Parameters, activations, gradients, and optimizer state

These are different objects and should not be confused:

- **Parameters** are the 63,912,192 learned numbers stored in the model checkpoint.
- **Activations** are temporary tensors produced by the forward pass for the current batch.
- **Gradients** describe how each parameter should change to reduce the current loss.
- **Optimizer state** contains AdamW's moving averages for each parameter.

Training memory is therefore much larger than the FP16 weight file alone. It must hold model parameters, gradients, optimizer statistics, current activations, temporary attention tensors, and CUDA workspace memory.

Inference does not need backward activations, gradients, or optimizer state, so it uses substantially less memory than training.

## 23. The central idea

Every training update answers one question:

> How should each learned weight change so the correct next tokens receive slightly higher probability next time?

Token embeddings learn useful token representations. Attention learns which earlier tokens matter. RoPE makes those relationships position-aware. SwiGLU layers transform the gathered context. The LM head turns the final representation into vocabulary scores. Cross-entropy measures the mistakes, backpropagation assigns responsibility to every trainable weight, and AdamW applies a controlled correction.

Repeating that process over many sequences turns the initially random 63,912,192 parameters into a language model.