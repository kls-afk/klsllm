# SwiGLU: Gate Projection and SiLU

**Gate projection + SiLU** is the first half of **SwiGLU**, the Feed-Forward Network (FFN) architecture used in modern LLMs such as Llama 3, Mistral, and Qwen.

Instead of passing a token through a single hidden layer, SwiGLU splits the path into two branches:

- A **Gate branch**, which acts as a smart dimmer switch using **SiLU**.
- An **Up branch**, which carries the content.

The outputs of these branches are then multiplied element by element.

---

## The Formula

For a token vector $x$:

$$
\operatorname{SwiGLU}(x)
=
\left(
\underbrace{\operatorname{SiLU}(xW_{\text{gate}})}_{\text{Gate (the dimmer switch)}}
\odot
\underbrace{(xW_{\text{up}})}_{\text{Content}}
\right)
W_{\text{down}}
$$

where:

- $\operatorname{SiLU}(z) = z \cdot \sigma(z) = \dfrac{z}{1 + e^{-z}}$. SiLU stands for **Sigmoid Linear Unit** and is also called **Swish**.
- $\odot$ means **element-by-element multiplication**, not matrix multiplication.

---

## Concrete Numerical Example

Suppose one token, **"flies"**, leaves the attention layer as a two-dimensional vector. The FFN expands it to three hidden neurons:

$$
d_{\text{model}} = 2
\quad\longrightarrow\quad
d_{\text{ffn}} = 3
$$

The input token is:

$$
x = \begin{bmatrix} 2.0 & -1.0 \end{bmatrix}
$$

## Step 1: Two Parallel Projections

The gate and up weight matrices both have shape $2 \times 3$:

$$
W_{\text{gate}} =
\begin{bmatrix}
1.0 & -1.0 & 0.0 \\
0.0 & 2.0 & 1.0
\end{bmatrix},
\qquad
W_{\text{up}} =
\begin{bmatrix}
3.0 & 1.0 & 2.0 \\
1.0 & 4.0 & 0.0
\end{bmatrix}
$$

Multiply $x$ by both matrices in parallel.

### Raw gate scores

Let $z = xW_{\text{gate}}$:

$$
\begin{aligned}
z
&=
\begin{bmatrix} 2.0 & -1.0 \end{bmatrix}
\begin{bmatrix}
1.0 & -1.0 & 0.0 \\
0.0 & 2.0 & 1.0
\end{bmatrix} \\
&=
\begin{bmatrix}
\mathbf{2.0} & \mathbf{-4.0} & \mathbf{-1.0}
\end{bmatrix}
\end{aligned}
$$

### Up content values

Let $u = xW_{\text{up}}$:

$$
\begin{aligned}
u
&=
\begin{bmatrix} 2.0 & -1.0 \end{bmatrix}
\begin{bmatrix}
3.0 & 1.0 & 2.0 \\
1.0 & 4.0 & 0.0
\end{bmatrix} \\
&=
\begin{bmatrix}
\mathbf{5.0} & \mathbf{-2.0} & \mathbf{4.0}
\end{bmatrix}
\end{aligned}
$$

---

## Step 2: Apply SiLU to the Gate Branch

Apply SiLU to each of the three raw gate scores:

$$
\operatorname{SiLU}(z)
= z \cdot \frac{1}{1 + e^{-z}}
$$

### Neuron 1: $z_1 = 2.0$

$$
2.0 \cdot \frac{1}{1 + e^{-2.0}}
\approx 2.0 \cdot 0.88
= \mathbf{1.76}
$$

This is a strong positive gate, so it amplifies the corresponding content value.

### Neuron 2: $z_2 = -4.0$

$$
-4.0 \cdot \frac{1}{1 + e^{4.0}}
\approx -4.0 \cdot 0.018
= \mathbf{-0.07}
$$

This value is nearly zero, so the gate almost shuts off the corresponding content.

### Neuron 3: $z_3 = -1.0$

$$
-1.0 \cdot \frac{1}{1 + e^{1.0}}
\approx -1.0 \cdot 0.27
= \mathbf{-0.27}
$$

This produces a small negative leak, unlike ReLU, which would output exactly zero.

The complete gate output is:

$$
\text{Gate Output}
=
\begin{bmatrix}
1.76 & -0.07 & -0.27
\end{bmatrix}
$$

---

## Step 3: Element-by-Element Multiplication

Multiply the SiLU gate by the up content position by position:

$$
\begin{aligned}
&\begin{bmatrix}
1.76 & -0.07 & -0.27
\end{bmatrix}
\odot
\begin{bmatrix}
5.0 & -2.0 & 4.0
\end{bmatrix} \\
&=
\begin{bmatrix}
1.76 \times 5.0 &
(-0.07) \times (-2.0) &
(-0.27) \times 4.0
\end{bmatrix}
\end{aligned}
$$

Therefore:

$$
\text{Gated Hidden State}
=
\begin{bmatrix}
\mathbf{8.80} & \mathbf{0.14} & \mathbf{-1.08}
\end{bmatrix}
$$

Finally, $W_{\text{down}}$ has shape $3 \times 2$ and projects

$$
\begin{bmatrix} 8.80 & 0.14 & -1.08 \end{bmatrix}
$$

back down to a $1 \times 2$ vector so that the result matches $d_{\text{model}} = 2$.

---

## Why This Works Better Than a Standard ReLU FFN

### 1. Context-dependent filtering

Even though Neuron 3 in $W_{\text{up}}$ produced a strong signal of $4.0$, the gate branch examined $x$ and determined that this feature was not relevant for the token. Its gate value of $-0.27$ suppresses and reverses the signal, producing $-1.08$.

### 2. Smooth gradients without dead neurons

ReLU hard-clips all negative values to zero, which also eliminates their gradients. SiLU instead curves smoothly below zero. For example, it produces $-0.27$ at $z = -1$ and approaches zero with $-0.07$ at $z = -4$. This smooth behavior can make optimization more stable.

---

## Possible Next Examples

- Why modern LLMs often shrink the FFN hidden size from $4d_{\text{model}}$ to $\frac{8}{3}d_{\text{model}}$ when using SwiGLU.
- How **Mixture of Experts (MoE)** allows multiple SwiGLU blocks to compete.