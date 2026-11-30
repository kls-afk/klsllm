# RoPE, KV Cache, and Self-Attention: A Numerical Example

Good catch: two things happened there. The brackets got stripped by Markdown formatting in the previous message, and using identical $[1, 0]$ vectors for every word was too artificial.

Here is a **proper, realistic example** for **"Time flies fast"** where each word has its own distinct embedding, $W_Q$, $W_K$, and $W_V$ compute different Q, K, and V vectors, and all numbers are written cleanly inside matrices.

---

## Setup: Inputs and Learned Weight Matrices

Let $d_{\text{model}} = 2$.

### 1. Input Token Embeddings ($X$)

Each word has its own distinct 2D embedding vector:

$$
X =
\begin{bmatrix}
2 & 0 \\
0 & 2 \\
1 & 1
\end{bmatrix}
\begin{array}{l}
\leftarrow x_0\ \text{("Time")} \\
\leftarrow x_1\ \text{("flies")} \\
\leftarrow x_2\ \text{("fast")}
\end{array}
$$

### 2. Learned Projection Matrices ($W_Q$, $W_K$, $W_V$)

$$
W_Q =
\begin{bmatrix}
1 & 0 \\
0 & 1
\end{bmatrix},
\qquad
W_K =
\begin{bmatrix}
0 & 1 \\
1 & 0
\end{bmatrix},
\qquad
W_V =
\begin{bmatrix}
10 & 0 \\
0 & 10
\end{bmatrix}
$$

> In a real model, these matrices are learned during training. Here, $W_Q$ passes features through, $W_K$ swaps the two coordinates, and $W_V$ scales them by 10.

---

## Step 1: Generate Token 1 ("Time", Position 0)

### 1. Project $x_0$ into unrotated Q, K, and V vectors

Given:

$$
x_0 = \begin{bmatrix} 2 & 0 \end{bmatrix}
$$

The projections are:

$$
q_{\text{raw}} =
\begin{bmatrix} 2 & 0 \end{bmatrix} W_Q =
\begin{bmatrix} 2 & 0 \end{bmatrix}
$$

$$
k_{\text{raw}} =
\begin{bmatrix} 2 & 0 \end{bmatrix} W_K =
\begin{bmatrix} 0 & 2 \end{bmatrix}
$$

$$
v_0 =
\begin{bmatrix} 2 & 0 \end{bmatrix} W_V =
\begin{bmatrix} 20 & 0 \end{bmatrix}
$$

### 2. Apply RoPE

At position 0, rotate by $0^\circ$:

$$
q_0 = \operatorname{rotate}\left(\begin{bmatrix} 2 & 0 \end{bmatrix}, 0^\circ\right)
= \begin{bmatrix} 2 & 0 \end{bmatrix}
$$

$$
k_0 = \operatorname{rotate}\left(\begin{bmatrix} 0 & 2 \end{bmatrix}, 0^\circ\right)
= \begin{bmatrix} 0 & 2 \end{bmatrix}
$$

### 3. Save $k_0$ and $v_0$ to the KV cache

$$
K_{\text{cache}} = \begin{bmatrix} 0 & 2 \end{bmatrix},
\qquad
V_{\text{cache}} = \begin{bmatrix} 20 & 0 \end{bmatrix}
$$

### 4. Compute attention and output

The attention score is:

$$
q_0 \cdot k_0 = (2)(0) + (0)(2) = 0
$$

With only one cached token:

$$
\operatorname{Softmax}\left(\begin{bmatrix} 0 \end{bmatrix}\right)
= \begin{bmatrix} 1.0 \end{bmatrix}
$$

Therefore, the output is:

$$
1.0 \begin{bmatrix} 20 & 0 \end{bmatrix}
= \mathbf{\begin{bmatrix} 20 & 0 \end{bmatrix}}
$$

---

## Step 2: Generate Token 2 ("flies", Position 1)

Keep $K_{\text{cache}}$ and $V_{\text{cache}}$ from Step 1 and process only:

$$
x_1 = \begin{bmatrix} 0 & 2 \end{bmatrix}
$$

### 1. Project $x_1$ into unrotated Q, K, and V vectors

$$
q_{\text{raw}} =
\begin{bmatrix} 0 & 2 \end{bmatrix} W_Q =
\begin{bmatrix} 0 & 2 \end{bmatrix}
$$

$$
k_{\text{raw}} =
\begin{bmatrix} 0 & 2 \end{bmatrix} W_K =
\begin{bmatrix} 2 & 0 \end{bmatrix}
$$

$$
v_1 =
\begin{bmatrix} 0 & 2 \end{bmatrix} W_V =
\begin{bmatrix} 0 & 20 \end{bmatrix}
$$

### 2. Apply RoPE

At position 1, rotate by $90^\circ$ counter-clockwise:

$$
\begin{bmatrix} a & b \end{bmatrix}
\longrightarrow
\begin{bmatrix} -b & a \end{bmatrix}
$$

Thus:

$$
q_1 = \operatorname{rotate}\left(\begin{bmatrix} 0 & 2 \end{bmatrix}, 90^\circ\right)
= \begin{bmatrix} -2 & 0 \end{bmatrix}
$$

$$
k_1 = \operatorname{rotate}\left(\begin{bmatrix} 2 & 0 \end{bmatrix}, 90^\circ\right)
= \begin{bmatrix} 0 & 2 \end{bmatrix}
$$

### 3. Append $k_1$ and $v_1$ to the KV cache

$$
K_{\text{cache}} =
\begin{bmatrix}
0 & 2 \\
0 & 2
\end{bmatrix}
\begin{array}{l}
\leftarrow \text{"Time"} \\
\leftarrow \text{"flies"}
\end{array},
\qquad
V_{\text{cache}} =
\begin{bmatrix}
20 & 0 \\
0 & 20
\end{bmatrix}
$$

### 4. Compute attention and output

Compute the scores $q_1 K_{\text{cache}}^T$:

- With "Time":

  $$
  \begin{bmatrix} -2 & 0 \end{bmatrix}
  \cdot
  \begin{bmatrix} 0 & 2 \end{bmatrix}
  = 0
  $$

- With "flies":

  $$
  \begin{bmatrix} -2 & 0 \end{bmatrix}
  \cdot
  \begin{bmatrix} 0 & 2 \end{bmatrix}
  = 0
  $$

After scaling by $\sqrt{2}$ and applying Softmax:

$$
\operatorname{Softmax}\left(\begin{bmatrix} 0 & 0 \end{bmatrix}\right)
= \begin{bmatrix} 0.50 & 0.50 \end{bmatrix}
$$

The output is:

$$
0.50 \begin{bmatrix} 20 & 0 \end{bmatrix}
+ 0.50 \begin{bmatrix} 0 & 20 \end{bmatrix}
= \mathbf{\begin{bmatrix} 10 & 10 \end{bmatrix}}
$$

---

## Step 3: Generate Token 3 ("fast", Position 2)

Now process only:

$$
x_2 = \begin{bmatrix} 1 & 1 \end{bmatrix}
$$

### 1. Project $x_2$ into unrotated Q, K, and V vectors

$$
q_{\text{raw}} =
\begin{bmatrix} 1 & 1 \end{bmatrix} W_Q =
\begin{bmatrix} 1 & 1 \end{bmatrix}
$$

$$
k_{\text{raw}} =
\begin{bmatrix} 1 & 1 \end{bmatrix} W_K =
\begin{bmatrix} 1 & 1 \end{bmatrix}
$$

$$
v_2 =
\begin{bmatrix} 1 & 1 \end{bmatrix} W_V =
\begin{bmatrix} 10 & 10 \end{bmatrix}
$$

### 2. Apply RoPE

At position 2, rotate by $180^\circ$:

$$
\begin{bmatrix} a & b \end{bmatrix}
\longrightarrow
\begin{bmatrix} -a & -b \end{bmatrix}
$$

Thus:

$$
q_2 = \operatorname{rotate}\left(\begin{bmatrix} 1 & 1 \end{bmatrix}, 180^\circ\right)
= \begin{bmatrix} -1 & -1 \end{bmatrix}
$$

$$
k_2 = \operatorname{rotate}\left(\begin{bmatrix} 1 & 1 \end{bmatrix}, 180^\circ\right)
= \begin{bmatrix} -1 & -1 \end{bmatrix}
$$

### 3. Append $k_2$ and $v_2$ to the KV cache

$$
K_{\text{cache}} =
\begin{bmatrix}
0 & 2 \\
0 & 2 \\
-1 & -1
\end{bmatrix}
\begin{array}{l}
\leftarrow \text{"Time"} \\
\leftarrow \text{"flies"} \\
\leftarrow \text{"fast"}
\end{array},
\qquad
V_{\text{cache}} =
\begin{bmatrix}
20 & 0 \\
0 & 20 \\
10 & 10
\end{bmatrix}
$$

### 4. Compute attention and output

Compute the scores $q_2 K_{\text{cache}}^T$:

- With "Time":

  $$
  \begin{bmatrix} -1 & -1 \end{bmatrix}
  \cdot
  \begin{bmatrix} 0 & 2 \end{bmatrix}
  = -2
  $$

- With "flies":

  $$
  \begin{bmatrix} -1 & -1 \end{bmatrix}
  \cdot
  \begin{bmatrix} 0 & 2 \end{bmatrix}
  = -2
  $$

- With "fast":

  $$
  \begin{bmatrix} -1 & -1 \end{bmatrix}
  \cdot
  \begin{bmatrix} -1 & -1 \end{bmatrix}
  = 2
  $$

Scale by $\sqrt{2} \approx 1.41$:

$$
\begin{bmatrix}
-1.41 & -1.41 & 1.41
\end{bmatrix}
$$

Apply Softmax:

$$
\begin{bmatrix}
0.05 & 0.05 & 0.90
\end{bmatrix}
$$

The output is:

$$
\begin{aligned}
&0.05 \begin{bmatrix} 20 & 0 \end{bmatrix}
+ 0.05 \begin{bmatrix} 0 & 20 \end{bmatrix}
+ 0.90 \begin{bmatrix} 10 & 10 \end{bmatrix} \\
&= \begin{bmatrix} 1 & 0 \end{bmatrix}
+ \begin{bmatrix} 0 & 1 \end{bmatrix}
+ \begin{bmatrix} 9 & 9 \end{bmatrix} \\
&= \begin{bmatrix} \mathbf{10} & \mathbf{10} \end{bmatrix}
\end{aligned}
$$

---

## Possible Next Examples

- **FlashAttention:** computing $QK^T$ in small tiles to save GPU memory.
- **LoRA:** updating $W_Q$ and $W_V$ with low-rank matrices.