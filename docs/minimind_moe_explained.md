# How MoE works in MiniMind

This guide explains MiniMind's Mixture of Experts (MoE) in practical steps. It follows the implementation in [`model/model_minimind.py`](../model/model_minimind.py) and the model flow shown in the architecture drawing below.

The drawing describes the MiniMind-3 MoE configuration: eight decoder blocks, four experts in each MoE feed-forward layer, and top-1 routing for each token. The code can also run other configurations. MoE is opt-in; the configuration default is `use_moe=False`.

![MiniMind MoE architecture, training, and inference](./minimind_moe_architecture_training_inference.svg)

## 1. The whole-model picture

Read the drawing from top to bottom:

1. Token IDs become embedding vectors.
2. The vectors pass through eight decoder blocks.
3. Each block performs causal attention, then uses an MoE feed-forward layer in place of an ordinary feed-forward layer.
4. The final normalized vectors go through the language-model head to produce vocabulary logits.
5. During training, the logits are compared with next-token labels using cross-entropy. The MoE layers also produce an auxiliary router-balancing loss.
6. During inference, the model still routes tokens through experts, but it does not calculate a training loss or update parameters.

MoE changes the feed-forward sublayer. It does **not** replace attention.

## 2. Where the MoE fits inside one decoder block

The relevant part of a MiniMind block is:

```text
block input
   |
   +--> RMSNorm --> causal attention --> add block-input residual
                                      |
                                      +--> RMSNorm --> MoE feed-forward --> add residual
```

In the code, `MiniMindBlock` first normalizes the block input and applies attention. It adds the attention result to the original block input. It then normalizes that result, passes it through `self.mlp`, and adds the MLP result as another residual:

```text
after_attention = block_input + attention(RMSNorm(block_input))
block_output    = after_attention + mlp(RMSNorm(after_attention))
```

When `use_moe=False`, `self.mlp` is an ordinary `FeedForward`. When `use_moe=True`, it is a `MOEFeedForward`. The surrounding attention and residual structure stays the same.

The router receives a token's hidden vector after attention and the second RMSNorm. So its decision is based on the token's current contextual representation, not a lookup on the raw word or token ID.

## 3. What the words “router” and “expert” mean here

An **expert** is an ordinary learned feed-forward network. It takes a hidden vector and returns another vector of the same hidden size.

The **router** is a learned linear layer that scores which expert or experts should process a token. In the code, the router is called `self.gate`. Do not confuse it with the `gate_proj` inside each expert:

- `MOEFeedForward.gate`: chooses experts.
- `FeedForward.gate_proj`: one of the internal projections inside an expert's SwiGLU-style feed-forward network.

The router does not have built-in labels such as “expert 0 is arithmetic.” If experts become specialized, that organization must emerge from training.

## 4. MiniMind's default settings

The MoE-specific defaults in `MiniMindConfig` are:

| Setting | Default | Meaning |
| --- | ---: | --- |
| `use_moe` | `False` | MoE must be enabled explicitly. |
| `num_experts` | `4` | Four experts in each MoE layer. |
| `num_experts_per_tok` | `1` | Each token selects one expert in each MoE layer. |
| `moe_intermediate_size` | `intermediate_size` | Width of the hidden layer inside each expert. |
| `norm_topk_prob` | `True` | Normalizes top-k weights; top-1 has a special straight-through rule. |
| `router_aux_loss_coef` | `5e-4` | Scale of the router-balancing term during training. |

These are defaults, not architectural laws. A config can override them.

The architecture drawing uses `hidden_size=768`, eight blocks, four experts per MoE block, and expert intermediate width `2432`. Its parameter counts describe that depicted configuration; other sizes have different counts.

## 5. One token's routing decision, with numbers

Suppose a token reaches an MoE layer as hidden vector `x`. The router applies a linear projection from hidden size `H` to the number of experts `E`:

```text
router_logits = gate(x)                 # shape [E]
router_scores = softmax(router_logits)   # shape [E]
```

For four experts, imagine the resulting scores are:

```text
expert ID:       0     1     2     3
router score:  0.05  0.72  0.18  0.05
```

With the default top-1 setting, `torch.topk` chooses expert 1 because `0.72` is the largest score. The model sends this token's hidden vector to expert 1:

```text
x --> expert_1(x) --> this token's MoE output
```

The next token in the same sequence can choose a different expert. A later layer makes another decision using a new hidden vector and that layer's own router. Routing is therefore **per token and per MoE layer**, not once per prompt or once per word type.

### A small batch example

Suppose a batch contains two sequences of three tokens each:

```text
input to one MoE layer: [batch=2, sequence=3, hidden=H]
```

The implementation flattens the first two dimensions, so the router sees six token vectors:

```text
[2, 3, H] --> [6, H]
```

It computes a routing decision for each of the six vectors. For example:

```text
token vector:       0  1  2  3  4  5
selected expert:    1  0  1  3  2  1
```

Expert 1 processes three of these tokens, expert 0 processes one, expert 2 one, and expert 3 one. In this batch, all four expert modules run, but **each token is processed by only its selected expert** under top-1 routing.

## 6. What happens after choosing an expert

Each expert is a separate `FeedForward` module with its own `gate_proj`, `up_proj`, and `down_proj` weights. Its calculation is:

```text
expert(x) = down_proj(SiLU(gate_proj(x)) * up_proj(x))
```

In the architecture drawing's configuration, one expert maps:

```text
768 --> 2432 --> 768
```

The code groups token rows by their selected expert:

1. Find the flattened token indices that selected expert `i`.
2. Run expert `i` on those rows only.
3. Multiply each expert output by that token's selected weight.
4. Add the result into that token's output row.
5. Reshape the output back to `[batch, sequence, hidden_size]`.

The output hidden size is unchanged, so it can be added to the block's residual stream.

The implementation uses a loop over experts plus masks and `index_add_`. It does not evaluate every expert for every token. It is also a simple PyTorch implementation rather than a specialized expert-parallel kernel, so fewer expert calculations per token do not guarantee lower wall-clock latency.

## 7. What the routing weights do

The model's default is top-1 routing with `norm_topk_prob=True`. In this case, the selected expert's **forward weight is exactly 1**. In the earlier example, the selected expert had router score `0.72`, but the forward output is not:

```text
0.72 * expert_1(x)
```

Instead, its forward output is:

```text
1.0 * expert_1(x)
```

The implementation uses this expression for the top-1 weight:

```text
top1 - top1.detach() + 1.0
```

The `top1` and `top1.detach()` values cancel in the forward pass, leaving `1.0`. In the backward pass, however, the detached value has no gradient, so a gradient can flow through the other `top1` term to the router's gate weights. This is called a **straight-through** gradient: it uses the discrete top-1 choice in the forward computation but provides a useful approximate gradient to the router.

For this specific top-1 probability calculation, MiniMind uses `x_flat.detach()`. Thus that router-gradient path updates the router gate weights, but does not send gradient into `x_flat` through this probability calculation. The token vector still receives gradients through the selected expert's computation and the residual/attention paths.

### If top-k is configured to be greater than one

With top-2 routing, suppose the selected experts have original probabilities `0.72` and `0.18`. If `norm_topk_prob=True`, MiniMind normalizes the selected scores:

```text
expert 1 weight = 0.72 / (0.72 + 0.18) = 0.8
expert 2 weight = 0.18 / (0.72 + 0.18) = 0.2
```

The output becomes:

```text
0.8 * expert_1(x) + 0.2 * expert_2(x)
```

That weighted combination is for the top-2 configuration; the default is top-1.

### How the router's linear layer is created and learned

The router layer is **created when the model is built**, not by backpropagation:

```python
self.gate = nn.Linear(hidden_size, num_experts, bias=False)
```

In the default four-expert case, this creates one learned weight matrix per MoE block:

```text
W_router shape = [num_experts, hidden_size] = [4, H]
```

PyTorch initializes that matrix when it creates the `nn.Linear` module. The router reuses the same matrix on every forward pass. Backpropagation later calculates gradients for this existing matrix, and the optimizer updates it during training. The next forward pass uses the updated matrix, which may produce different scores for the same input.

```text
construct model
  -> initialize W_router
  -> forward pass uses W_router to score experts
  -> training loss is calculated
  -> backprop calculates dL/dW_router
  -> optimizer updates W_router
  -> later forward passes use the updated W_router
```

So backpropagation **trains** the router; it does not invent or recreate the layer.

### A small linear-layer example

Use a toy hidden vector with three values and four experts:

```text
x = [1, 0, 0]                 shape [H] = [3]
W_router                      shape [E,H] = [4,3]
router_logits = x W_router^T  shape [E] = [4]
```

Suppose the current router weight matrix is:

```text
W_router =
[[-2.996, 0, 0],   # expert 0's row
 [-0.329, 0, 0],   # expert 1's row
 [-1.715, 0, 0],   # expert 2's row
 [-2.996, 0, 0]]   # expert 3's row
```

Each expert score is a dot product between `x` and one row of `W_router`:

```text
router_logits = x W_router^T
              = [-2.996, -0.329, -1.715, -2.996]
```

Softmax converts the logits into the router probabilities:

```text
scores = softmax(router_logits)
       ~= [0.05, 0.72, 0.18, 0.05]
```

These are toy numbers chosen to make the arithmetic visible; they are not values from a trained MiniMind checkpoint. The important tensor connection is that one hidden vector of size `H` becomes `E` scores, one for each expert.

### How the probability tensor selects and gathers expert inputs

For a batch with `B=2` sequences, `S=3` tokens per sequence, `H=768`, and `E=4` experts, the forward tensors have these shapes:

```text
input to MoE u             [2, 3, 768]
flattened token rows       [6, 768]
router weight              [4, 768]
router logits              [6, 4]
router probabilities       [6, 4]
top-1 indices              [6, 1]
top-1 weights              [6, 1]
```

In code-like form:

```python
u_flat = u.view(-1, hidden_size)          # [B*S, H] = [6, 768]
scores = softmax(gate(u_flat), dim=-1)    # [6, 4]
topk_weight, topk_idx = topk(scores, k=1) # each [6, 1]
```

For example, the rows of `scores` might be:

```text
token row:       0                     1                     2
scores:          [0.05,0.72,0.18,0.05]  [0.60,0.10,0.20,0.10]  [0.10,0.10,0.15,0.65]
selected expert: 1                     0                     3

token row:       3                     4                     5
scores:          [0.12,0.70,0.08,0.10]  [0.05,0.20,0.70,0.05]  [0.55,0.15,0.20,0.10]
selected expert: 1                     2                     0
```

`torch.topk` chooses the largest score in each row. The resulting integer `topk_idx` is the connection from the router to expert dispatch: it tells the code which token row to gather for each expert. The probabilities are not concatenated to the hidden vector, and the integer expert IDs are not treated as vocabulary tokens.

The code then loops over expert IDs. For expert `e`, it checks which rows selected `e`, gathers those rows from `u_flat`, runs that expert, and puts its results back into the corresponding output rows:

```python
mask = (topk_idx == e)
token_idx = mask.any(dim=-1).nonzero().flatten()
expert_input = u_flat[token_idx]                    # [tokens_for_e, H]
expert_output = experts[e](expert_input)            # [tokens_for_e, H]
y.index_add_(0, token_idx, expert_output * weight)  # accumulate in [B*S, H]
```

For the example above, the selected row indices are:

```text
expert 0 receives token rows [1, 5]
expert 1 receives token rows [0, 3]
expert 2 receives token row  [4]
expert 3 receives token row  [2]
```

Each expert returns vectors with the same hidden size `H`. `index_add_` scatters those vectors back to the original token positions. Finally, the output is reshaped from `[B*S,H]` back to `[B,S,H]`.

With top-1 and the default `norm_topk_prob=True`, the selected expert's output weight in the forward pass is 1. The probability selected by top-k is still used in the straight-through gradient path described above. With top-k greater than one, the selected expert outputs are combined using their normalized probabilities.

### How attention's residual connects to the router and experts

Let `h` be the block input and `A` the attention operation. MiniMind first calculates:

```text
h_attn = h + A(RMSNorm(h))
```

Then the same attention-residual tensor is normalized and passed into the MoE:

```text
u = RMSNorm(h_attn)
moe_output = MOEFeedForward(u)
h_next = h_attn + moe_output
```

Inside `MOEFeedForward`, `u` branches into two uses:

```text
u
├── router Linear + softmax + top-k  -> decides which expert gets each row
└── selected expert feed-forward     -> computes transformed row(s)
```

The router controls dispatch and output weighting; it does not itself produce the hidden-size output. Separately, `h_attn` bypasses both router and experts and goes directly to the final residual addition. Thus the attention result is connected to the router and experts through `u`, and also has a direct residual-skip path to `h_next`.

### What backpropagation changes in the router

The forward pass uses the current `W_router` to make its probability and index tensors. Backpropagation follows only after the training loss has been computed:

- The selected expert's output receives the next-token task gradient.
- The default top-1 straight-through weight gives the router gate weights a task-gradient path.
- The router-balancing auxiliary loss supplies another gradient through the router probabilities.
- The discrete top-k index itself is not differentiable; a tiny score change does not produce an ordinary smooth gradient through an integer index.

#### The top-1 tensor graph: what gets a gradient?

![Compact single-token tensor and gradient connections in a MiniMind MoE layer](./minimind_moe_single_token_tensor_graph.svg)

For one token, the forward computation can be separated into three paths:

```text
                        router path
u -> router Linear -> logits -> softmax -> probabilities p
                                             |
                                             +--> top-k index = 1 (integer choice)
                                             |       |
                                             |       +--> selects expert 1
                                             |
                                             +--> selected p1 -> straight-through weight w

                        expert path
u -------------------------------------------> expert 1(u) = q

                        combine path
selected expert output q * weight w -> MoE output m -> rest of model -> loss
```

The top-k index is a hard integer choice. In the example, it is `1`, meaning expert 1. Backpropagation does **not** differentiate through the integer `1` and smoothly turn it into `2`. There is no ordinary derivative for that discrete choice.

Instead, MiniMind's default top-1 path also makes a selected weight:

```text
w = p1 - stop_gradient(p1) + 1
```

`stop_gradient` here means the same operation as PyTorch's `.detach()`: it keeps the value but blocks gradient through that copy. In the forward pass:

```text
w = p1 - p1 + 1 = 1
```

So the expert output is used at full strength. In the backward pass, the detached copy contributes no gradient, so the expression acts as though:

```text
dw/dp1 = 1
```

This is a **surrogate gradient** for learning the router. It does not make the discrete index differentiable; it gives the selected probability a gradient path that can adjust the router's weights over training updates.

#### A tiny scalar example of the backward paths

Suppose the router probabilities are:

```text
p = [0.05, 0.72, 0.18, 0.05]
top-k index = 1
p1 = 0.72
```

Suppose expert 1 returns the scalar `q=2` for this simplified example. The straight-through weight and MoE output are:

```text
w = 0.72 - stop_gradient(0.72) + 1 = 1
m = w * q = 1 * 2 = 2
```

Now imagine the rest of the model sends an incoming gradient `dL/dm = 3`. For the multiplication `m=w*q`, the chain rule gives:

```text
dL/dq = (dL/dm) * w = 3 * 1 = 3
dL/dw = (dL/dm) * q = 3 * 2 = 6
```

The first gradient (`3`) trains the selected expert's computation. The second (`6`) passes through the straight-through expression to the selected probability `p1`, then through softmax and the router linear layer to update router weights. The integer top-k index remains fixed at `1` for this backward pass.

In the real model, `q` is a hidden-size vector rather than a scalar; the multiplication gradient uses the corresponding vector dot products. The scalar example isolates the key point: **the task loss trains the selected expert directly and trains the router through the surrogate weight, not through the integer expert ID.**

MiniMind computes this top-1 probability using `U_flat.detach()`. Thus, this task-loss router path can update the router matrix using the token's values, but does not send gradient to `U_flat` through this probability calculation. The expert path still sends gradient to its input. In addition, the balancing loss uses the regular, non-detached router probabilities, providing a separate gradient path to the router (and its input).

For the linear map `R = U_flat W_router^T`, let `G = ∂L/∂R` be the gradient arriving at the router logits. The corresponding weight gradient has shape `[E,H]`:

```text
∂L/∂W_router = G^T U_flat
shape         [E,N] × [N,H] = [E,H]
```

### Small numeric example of the weight-gradient matrix

Use two token rows, hidden size two, and two experts. These small dimensions make the multiplication easy to inspect:

```text
U_flat = [[ 1, 2],       shape [N,H] = [2,2]
          [-1, 1]]

G      = [[ 0.1, -0.2],  shape [N,E] = [2,2]
          [ 0.3,  0.4]]
```

`G` is the gradient at each token's router logits. For example, `G[0,0]=0.1` means the loss gradient for token row 0's expert-0 router logit is `0.1`. These values are made up just to demonstrate the tensor multiplication.

Transpose `G`, then multiply by the two input rows:

```text
G^T = [[ 0.1, 0.3],
       [-0.2, 0.4]]

∂L/∂W_router = G^T U_flat

             = [[ 0.1, 0.3],    [[ 1, 2],
                [-0.2, 0.4]]  *  [-1, 1]]

             = [[-0.2, 0.5],
                [-0.6, 0.0]]
```

The result has one row per expert and one column per input feature:

```text
                  hidden feature 0   hidden feature 1
expert 0 gradient       -0.2               0.5
expert 1 gradient       -0.6               0.0
```

For example, the gradient for expert 0's first feature weight is the sum of its contributions from both tokens:

```text
G[token 0, expert 0] * U[token 0, feature 0]
+ G[token 1, expert 0] * U[token 1, feature 0]
= 0.1 * 1 + 0.3 * (-1)
= -0.2
```

Each token contributes to the router weights according to two things: the gradient at each expert score (`G`) and that token's input feature (`U_flat`). Contributions from different tokens are added together.

### What `detach()` changes—and what it does not

`U_flat.detach()` has the **same numeric values** as `U_flat`. It only tells autograd not to send a gradient backward through that particular input edge.

A tiny scalar example:

```text
u = 3
w = 2
q = w * u = 6
```

If `u` is detached before the multiplication, the forward result is still `6`. A loss gradient can still update `w`, because the output still depends on `w`. But that detached branch does not send a gradient back to the earlier operation that produced `u`.

In MiniMind's default top-1 straight-through path, the selected probability is recomputed using `gate(U_flat.detach())`. This lets the task-loss gradient update the router gate weights using the token's numeric values, while blocking that specific gradient path from flowing into `U_flat`.

Other gradient paths remain:

- The selected expert's feed-forward computation can send task-loss gradients into `U_flat`.
- The regular router probabilities are computed from non-detached `U_flat`; the balancing loss can send gradients through those scores into the router and its input.
- The integer top-1 expert index itself remains a discrete choice and has no ordinary smooth gradient.

The task-loss and balance-loss contributions are added together when optimizing the combined objective. Their gradients accumulate into the same router weight parameter; `detach()` blocks only the specified path, not every gradient to the router.

### How the optimizer changes the router weights

For intuition, use the example gradient above and a simple gradient-descent learning rate of `0.1`:

```text
W_router_new = W_router_old - 0.1 * ∂L/∂W_router
```

The updates to the four example weights are:

```text
expert 0, feature 0: add 0.02   (subtracting 0.1 * -0.2)
expert 0, feature 1: subtract 0.05
expert 1, feature 0: add 0.06
expert 1, feature 1: no change for this example's gradient
```

MiniMind uses an optimizer rather than this bare SGD example, so the exact update also depends on optimizer state and settings. But the sequence is the same: compute gradients for the existing matrix, update it, and use the updated matrix on later forward passes. That changes the router logits and probabilities; if scores reorder, top-k can select a different expert.

## 8. Why the model has more total parameters than active parameters

Every expert has its own weights. In the architecture drawing's configuration:

- One expert has `5,603,328` parameters.
- Four experts have `22,413,312` parameters per MoE block.
- The router has `3,072` parameters per block.
- The model has `198,416,640` total parameters.
- The drawing estimates `63,936,768` active parameters per token.

“Total” counts all expert weights because they must all be stored. “Active per token” counts the shared model path and the selected expert path, rather than all four expert paths.

This does not mean only one expert runs for an entire batch. Different tokens in a batch can select different experts. Nor does it mean the unselected expert weights disappear from memory.

The drawing's `64M active` is a rounded description of the active-parameter estimate for the shown configuration. It is not a claim that the model stores only 64M parameters.

## 9. The router-balancing loss during training

If nearly every token is sent to one expert, other experts may receive few training examples. MiniMind adds a small auxiliary loss to encourage a less concentrated traffic pattern.

For each MoE layer, the code computes two quantities:

- **Load:** how often each expert was selected by top-k routing. With default top-1, this is the fraction of tokens assigned to each expert.
- **Importance:** the average router probability for each expert across the tokens.

For default top-1, the layer's auxiliary term is:

```text
aux_loss = num_experts * sum(load * importance) * router_aux_loss_coef
```

For example, suppose eight token assignments produce counts `[4, 2, 1, 1]`:

```text
load = [0.50, 0.25, 0.125, 0.125]
```

Suppose their average router probabilities are:

```text
importance = [0.50, 0.25, 0.15, 0.10]
```

With four experts, the unscaled expression is:

```text
4 * (0.50*0.50 + 0.25*0.25 + 0.125*0.15 + 0.125*0.10)
= 1.375
```

At the default coefficient `5e-4`, the layer contributes:

```text
1.375 * 0.0005 = 0.0006875
```

The term is a nudge toward balancing, not a requirement that every batch use every expert equally. Under perfectly even loads and scores with four experts, the unscaled expression is 1, so that layer contributes `0.0005`.

The model sums the auxiliary terms across its MoE layers. During training, the objective is generally:

```text
total loss = next-token cross-entropy + summed router auxiliary loss
```

The cross-entropy teaches the model to predict the next token. The auxiliary term discourages pathological router imbalance. It does not tell an expert what human-readable skill to learn.

## 10. Training versus inference

### During training

For each batch:

1. The router selects experts for tokens at each MoE layer.
2. Selected experts produce their token outputs.
3. The language-model head produces vocabulary logits.
4. Cross-entropy compares those logits with shifted next-token labels.
5. The model adds the router auxiliary loss when MoE is enabled and training.
6. Backpropagation updates the selected experts, router gates, and shared model parameters through their applicable gradients.

The router's top-k indices are discrete and do not have an ordinary smooth derivative. The straight-through top-1 weight and differentiable router scores in the auxiliary loss provide router learning signals.

If an expert receives no tokens in a training batch, the code adds a zero-valued dependency on its parameters. This does not change the numerical output; it helps distributed training keep the expert parameters connected to the computation graph.

### During inference

The router still chooses an expert and the selected expert still transforms each token. But there are no target labels, no cross-entropy optimization, and no optimizer update. The implementation sets the auxiliary loss to zero when the model is not training.

So inference still uses MoE routing; it simply does not train the router to balance its traffic.

## 11. Enabling MoE and loading the matching model

MoE is off by default. The pretraining script can enable it with:

```powershell
python trainer/train_pretrain.py --use_moe 1
```

The checkpoint name includes `_moe`, for example:

```text
pretrain_768_moe.pth
```

Evaluation and serving must use a matching MoE configuration when loading that checkpoint. A dense configuration does not have the same expert and router parameters.

## 12. What not to infer from the diagram

- **Four experts are the default shown, not a universal MoE size.** Configuration can change expert count and top-k.
- **Experts do not have predefined specialties.** Any specialization must emerge from optimization and data.
- **Routing is per token, per MoE layer.** It is not a sentence-level or permanent word-level assignment.
- **The router probability is not the next-word probability.** One selects an expert; the other selects a vocabulary token.
- **Top-1 router confidence does not scale the expert output in the default forward pass.** Its forward weight is 1, with a straight-through gradient for router learning.
- **Only the selected experts process a token, but all expert weights are stored.**
- **MoE does not automatically make this implementation faster.** Runtime depends on token grouping, batch size, hardware, and kernel efficiency.

## 13. A short end-to-end trace

For one token at one MoE block:

```text
contextual hidden vector x
  -> router linear layer produces 4 expert scores
  -> router softmax assigns probabilities
  -> top-1 picks one expert, e.g. expert 1
  -> expert 1 transforms x
  -> expert result is added to the residual stream
  -> later blocks continue processing
  -> language-model head predicts the next vocabulary token
```

During training, the next-token cross-entropy trains the model's predictions, while the auxiliary loss nudges the router toward balanced expert usage. During inference, routing and expert computation remain, but the training losses and parameter updates are absent.
