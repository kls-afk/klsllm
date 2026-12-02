# Backpropagation Through Softmax and Cross-Entropy

This guide explains how the gradient is calculated when a neural network produces class scores, softmax turns those scores into probabilities, and cross-entropy compares those probabilities with a target. It starts with the key result, derives it, then follows the gradient backward into weights and earlier layers.

The central result is:

```text
gradient with respect to logits = predicted probabilities - target probabilities
```

In symbols:

```text
dL/dz = p - y
```

This compact expression is the result of applying the chain rule through softmax and cross-entropy together.

## 1. What backpropagation is trying to calculate

A neural network has parameters: weights and biases. Training tries to change them so a scalar loss becomes smaller.

For one parameter `w`, gradient descent makes the update:

```text
new w = old w - learning_rate * dL/dw
```

The gradient `dL/dw` says how sensitive the loss is to that parameter:

- Positive gradient: increasing `w` would increase the loss, so gradient descent nudges `w` down.
- Negative gradient: increasing `w` would decrease the loss, so gradient descent nudges `w` up.
- Zero gradient: a tiny change to `w` has no first-order effect on the loss.

Usually a parameter is not directly connected to the loss. It affects an intermediate activation, which affects another activation, which eventually affects the output. Backpropagation applies the chain rule repeatedly to carry the loss signal backward through these steps.

## 2. One classification example: scores, probabilities, and target

Suppose a model must choose one of four classes:

```text
class 0: "mat"
class 1: "cat"
class 2: "dog"
class 3: "."
```

The final layer produces raw scores called **logits**:

```text
z = [2.0, 1.0, -0.5, -1.0]
```

Logits are not probabilities. They can be any real values. Softmax converts them into probabilities that sum to 1:

```text
p_i = exp(z_i) / sum_k exp(z_k)
```

For these logits, approximately:

```text
p = [0.667, 0.245, 0.055, 0.033]
```

The correct class is `"mat"`, so a one-hot target vector is:

```text
y = [1, 0, 0, 0]
```

The `1` marks the correct class. The zeros mark incorrect classes.

## 3. Cross-entropy measures how much probability went to the answer

For target distribution `y` and predicted probabilities `p`, cross-entropy is:

```text
L = -sum_i y_i * log(p_i)
```

With a one-hot target, only the correct class contributes:

```text
L = -(1 * log(0.667) + 0 + 0 + 0)
  = -log(0.667)
  ~= 0.405
```

If the model gave the correct answer probability `0.1`, the loss would be:

```text
loss = -log(0.1)
     = -(-2.302585...)
     ~= 2.303
```

Here, `0.1` means the model assigned a 10% chance to the answer that we know is correct. Since the target is one-hot, the incorrect classes have target value zero and contribute nothing to the cross-entropy sum. Only the correct class's probability is used:

```text
L = -(1 * log(0.1) + 0 * log(p_1) + 0 * log(p_2) + ...)
  = -log(0.1)
```

The `log` here is the natural logarithm. Because `0.1` is between zero and one, `log(0.1)` is negative (approximately `-2.303`). Cross-entropy puts a minus sign in front, turning that into a positive loss of approximately `2.303`.

The logarithm also makes the penalty grow as the model assigns less probability to the correct answer:

| Probability assigned to the correct answer | Cross-entropy `-log(p)` | Interpretation |
| ---: | ---: | --- |
| `0.9` | `0.105` | The model was fairly confident and correct. |
| `0.667` | `0.405` | The model favored the correct answer, but was unsure. |
| `0.5` | `0.693` | The model gave the correct answer an even chance. |
| `0.1` | `2.303` | The model thought the correct answer was unlikely. |
| `0.01` | `4.605` | The model was very confident in alternatives instead. |

So the lower probability for the correct answer produces a larger loss. If the correct answer's probability approaches 1, `log(p)` approaches zero and the loss approaches zero. If its probability approaches zero, the loss grows very large: the model is saying the correct answer is extremely unlikely.

With the natural logarithm, the loss is measured in **nats**. The unit is usually not important when training; what matters is that examples with less probability assigned to the correct answer receive a larger penalty.

For a one-hot target whose correct class is `t`, this equation simplifies to:

```text
L = -log(p_t)
```

## 4. The softmax derivative

To find how the loss changes with a logit `z_j`, first consider how every probability `p_i` changes when `z_j` changes.

The softmax derivative is:

```text
dp_i/dz_j = p_i * (1 - p_i)    when i = j
dp_i/dz_j = -p_i * p_j         when i != j
```

Here, `i` tells us **which probability we are measuring**, and `j` tells us **which logit we are nudging**. The derivative asks:

> If I make logit `z_j` a tiny bit larger, how does probability `p_i` change, while holding the other logits fixed?

### When `i = j`: a logit affects its own probability

When we nudge `z_j`, the numerator `exp(z_j)` in its own softmax probability grows. Its probability therefore goes up. The rate of change is:

```text
dp_j/dz_j = p_j * (1 - p_j)
```

The factor `(1 - p_j)` matters because probabilities cannot grow without taking probability mass from other classes. If `p_j` is already near 1, there is little probability left to take, so its rate of increase is small.

### When `i != j`: a logit affects the other probabilities

Every class probability shares the same softmax denominator. Raising `z_j` increases that denominator, even for classes other than `j`. Their probabilities go down:

```text
dp_i/dz_j = -p_i * p_j
```

The minus sign means “down.” The size depends on both probabilities: changing the score for a likely class has a larger effect, and a class that already has more probability gives up more.

### Numerical example

Use the probabilities from the earlier example:

```text
p = [0.667, 0.245, 0.055, 0.033]
```

Now imagine nudging only the first logit, `z_0`, upward. For its own probability:

```text
dp_0/dz_0 = 0.667 * (1 - 0.667)
          ~= +0.222
```

For each other probability:

```text
dp_1/dz_0 = -0.245 * 0.667 ~= -0.163
dp_2/dz_0 = -0.055 * 0.667 ~= -0.037
dp_3/dz_0 = -0.033 * 0.667 ~= -0.022
```

These are rates of change, not the probabilities themselves. For a very small logit increase of `0.01`, the first-order estimated changes are those derivatives multiplied by `0.01`:

```text
change in p ~= [+0.00222, -0.00163, -0.00037, -0.00022]
```

The first probability rises and the others fall. The changes add to approximately zero, because softmax probabilities must continue to sum to 1. The tiny rounding difference in displayed numbers comes from rounding the probabilities and derivatives.

### Full derivation using the quotient rule

We will differentiate a probability `p_i` with respect to one particular logit `z_j`. The two indices have different jobs:

- `i` identifies the probability whose change we are measuring.
- `j` identifies the logit we are changing.

Start with the softmax definition:

$$
p_i = \frac{e^{z_i}}{S},
\qquad
S = \sum_{k=1}^{C} e^{z_k}.
$$

`S` is the normalizing sum shared by every class. It makes all the probabilities add up to one.

#### First find how the numerator and denominator change

The derivative of an exponential with respect to its own input is itself:

$$
\frac{\partial e^{z_j}}{\partial z_j} = e^{z_j}.
$$

The sum `S` contains one term for each logit. When differentiating `S` with respect to `z_j`, all terms other than `e^{z_j}` are constants, so:

$$
\frac{\partial S}{\partial z_j}
= \sum_{k=1}^{C} \frac{\partial e^{z_k}}{\partial z_j}
= e^{z_j}.
$$

For any differentiable numerator `u` and denominator `v`, the quotient rule is:

$$
\frac{d}{dx}\left(\frac{u}{v}\right)
= \frac{u'v - uv'}{v^2}.
$$

Here, the numerator is `e^{z_i}` and the denominator is `S`. Which parts depend on `z_j` depends on whether `i` and `j` are equal. That gives the two cases.

#### Case 1: `i = j` — changing a logit changes its own probability

We want the derivative of:

$$
p_j = \frac{e^{z_j}}{S}
$$

with respect to `z_j`. Apply the quotient rule:

$$
\frac{\partial p_j}{\partial z_j}
= \frac{
  \left(\frac{\partial e^{z_j}}{\partial z_j}\right)S
  - e^{z_j}\left(\frac{\partial S}{\partial z_j}\right)
}{S^2}.
$$

Substitute the derivatives found above:

$$
\frac{\partial p_j}{\partial z_j}
= \frac{e^{z_j}S - e^{z_j}e^{z_j}}{S^2}.
$$

Split the fraction:

$$
\frac{\partial p_j}{\partial z_j}
= \frac{e^{z_j}S}{S^2}
  - \frac{e^{z_j}e^{z_j}}{S^2}.
$$

The first term is `e^{z_j}/S`, which is `p_j`. The second term is `(e^{z_j}/S)(e^{z_j}/S)`, which is `p_j^2`. Therefore:

$$
\frac{\partial p_j}{\partial z_j}
= p_j - p_j^2
= p_j(1-p_j).
$$

This derivative is positive: nudging a class's own logit upward nudges its own probability upward.

#### Case 2: `i != j` — changing one logit changes another class's probability

Now consider:

$$
p_i = \frac{e^{z_i}}{S},
\qquad i \ne j.
$$

The numerator `e^{z_i}` does not depend on `z_j`, so its derivative with respect to `z_j` is zero. The denominator still contains `e^{z_j}`, so its derivative is `e^{z_j}`. Apply the quotient rule:

$$
\frac{\partial p_i}{\partial z_j}
= \frac{0 \cdot S - e^{z_i}e^{z_j}}{S^2}
= -\frac{e^{z_i}e^{z_j}}{S^2}.
$$

Split the fraction into two softmax probabilities:

$$
\frac{\partial p_i}{\partial z_j}
= -\left(\frac{e^{z_i}}{S}\right)
   \left(\frac{e^{z_j}}{S}\right)
= -p_i p_j.
$$

This derivative is negative: raising `z_j` increases the shared denominator, which lowers the probability of every other class.

#### One compact formula for both cases

Let `I(i=j)` be 1 when `i=j` and 0 otherwise. The two results can be written together as:

$$
\frac{\partial p_i}{\partial z_j}
= p_i\left(I(i=j)-p_j\right).
$$

If `i=j`, this becomes `p_j(1-p_j)`. If `i != j`, it becomes `-p_i p_j`.

#### Sanity check: the probability changes must add to zero

Softmax probabilities always sum to 1:

$$
\sum_{i=1}^{C} p_i = 1.
$$

If we nudge one logit `z_j`, the total probability must still be 1. Therefore, the derivatives of all probabilities with respect to `z_j` must sum to zero:

$$
\sum_{i=1}^{C}\frac{\partial p_i}{\partial z_j}
= \frac{\partial p_j}{\partial z_j}
  + \sum_{i\ne j}\frac{\partial p_i}{\partial z_j}.
$$

Substitute the two cases:

$$
= p_j(1-p_j) + \sum_{i\ne j}(-p_i p_j)
$$

Factor out `p_j` from the second sum:

$$
= p_j(1-p_j) - p_j\sum_{i\ne j}p_i.
$$

Since all probabilities add to 1, the probabilities other than `p_j` add to `1-p_j`:

$$
= p_j(1-p_j) - p_j(1-p_j)
= 0.
$$

So the probability gained by class `j` is exactly balanced by the probability lost by the other classes. This confirms that the two derivative formulas are consistent with softmax probabilities continuing to sum to one.

## 5. Deriving the logit gradient one step at a time

Start with cross-entropy:

```text
L = -sum_i y_i * log(p_i)
```

Differentiate with respect to a probability:

```text
dL/dp_i = -y_i / p_i
```

Now apply the chain rule to a logit `z_j`. The loss depends on `z_j` through all the probabilities:

```text
dL/dz_j = sum_i (dL/dp_i) * (dp_i/dz_j)
```

Substitute the two derivatives:

```text
dL/dz_j
  = sum_i (-y_i/p_i) * p_i * (I(i=j) - p_j)
```

The `p_i` terms cancel:

```text
dL/dz_j
  = -sum_i y_i * (I(i=j) - p_j)
```

Split the sum:

```text
dL/dz_j
  = -y_j + p_j * sum_i y_i
```

For a valid target distribution, its entries sum to 1:

```text
sum_i y_i = 1
```

Therefore:

```text
dL/dz_j = p_j - y_j
```

Since this holds for every class:

```text
dL/dz = p - y
```

The target does not have to be one-hot for this derivation. It can be a probability distribution, such as a label-smoothed target, as long as its entries sum to 1.

## 6. Read the gradient using the numbers

For the example:

```text
p     = [0.667, 0.245, 0.055, 0.033]
y     = [1,     0,     0,     0    ]
p - y = [-0.333, +0.245, +0.055, +0.033]
```

Each entry is the gradient for one logit:

| Class | Probability `p_j` | Target `y_j` | Gradient `p_j - y_j` | Gradient-descent effect |
| --- | ---: | ---: | ---: | --- |
| mat | 0.667 | 1 | -0.333 | Raise its logit |
| cat | 0.245 | 0 | +0.245 | Lower its logit |
| dog | 0.055 | 0 | +0.055 | Lower its logit |
| . | 0.033 | 0 | +0.033 | Lower its logit |

Why does a negative gradient raise a logit? The update subtracts the gradient:

```text
z_new = z_old - learning_rate * gradient
```

For `"mat"`:

```text
z_new = z_old - learning_rate * (-0.333)
      = z_old + learning_rate * 0.333
```

So the `"mat"` score is nudged upward. For an incorrect class with a positive gradient, its score is nudged downward.

For a one-hot target, the correct class gradient is `p_t - 1`, which is negative unless its probability is already 1. An incorrect class gradient is `p_j`, which is positive unless its probability is already 0.

## 7. A second numerical example: the model is very wrong

Suppose there are three classes and class 2 is correct:

```text
p = [0.80, 0.15, 0.05]
y = [0,    0,    1   ]
```

Then:

```text
dL/dz = p - y
      = [0.80, 0.15, -0.95]
```

The model gave 80% probability to class 0, even though class 2 is correct. Gradient descent pushes class 0's logit down and class 2's logit up. The correct-class gradient is close to -1 because the model was very confident in the wrong answer.

Now suppose the model is already nearly correct:

```text
p = [0.02, 0.03, 0.95]
y = [0,    0,    1   ]
```

Then:

```text
dL/dz = [0.02, 0.03, -0.05]
```

The same directions apply, but the corrections are smaller because the prediction is already close to the target.

## 8. Why the gradient does not contain a `1/p` spike

Differentiating cross-entropy with respect to probability gives:

```text
dL/dp_i = -y_i/p_i
```

On its own, `1/p_i` can be very large when `p_i` is tiny. But the probability is not the independent output of the model; it came from softmax. When the chain rule carries the derivative through softmax, the probability terms cancel and the logit gradient is:

```text
p - y
```

For one-hot labels, each component lies between -1 and +1. This avoids an unbounded `1/p` term at the **logit-gradient step**.

This does not prove that every gradient in a deep network is always small. Earlier layers can still have vanishing or exploding gradients due to their own weights, activations, depth, and other factors. The precise claim is that the softmax-cross-entropy derivative with respect to logits has this simple bounded form for one-hot targets.

## 9. From logits to the weights of a final linear layer

Suppose the logits come from a linear layer:

```text
z = h W + b
```

Use row-vector notation:

- `h` has shape `[1, hidden_size]`.
- `W` has shape `[hidden_size, number_of_classes]`.
- `b` has shape `[1, number_of_classes]`.
- `z` has shape `[1, number_of_classes]`.

Let:

```text
delta = dL/dz = p - y
```

The chain rule gives:

```text
dL/dW = h_transpose * delta
dL/db = delta
dL/dh = delta * W_transpose
```

The first equation is an outer product. For each weight, its gradient is the input feature value times the error for the class connected to that weight.

### Concrete matrix example

Suppose:

```text
h     = [1, 2]
delta = [0.7, -0.8, 0.1]
```

The target might be class 1, and the probabilities might be `[0.7, 0.2, 0.1]`, giving `delta = [0.7, -0.8, 0.1]`.

The weight gradient is:

```text
dL/dW = h_transpose * delta

      = [1] * [ 0.7, -0.8, 0.1]
        [2]

      = [[0.7, -0.8, 0.1],
         [1.4, -1.6, 0.2]]
```

The bias gradient is:

```text
dL/db = [0.7, -0.8, 0.1]
```

With learning rate `0.1`, the update to the weight row connected to the second feature is:

```text
old row = [w_20, w_21, w_22]
new row = old row - 0.1 * [1.4, -1.6, 0.2]
        = [w_20 - 0.14, w_21 + 0.16, w_22 - 0.02]
```

The class-1 weight increases because its gradient was negative. The other two decrease because their gradients were positive. The amount is also scaled by the input feature: the second feature was `2`, so its gradients are twice those for the first feature.

## 10. Passing the error to the previous layer

The gradient with respect to the input features is:

```text
dL/dh = delta * W_transpose
```

For example, if:

```text
W = [[ 1.0, -1.0,  0.5],
     [ 0.5,  1.0, -0.5]]
```

then:

```text
W_transpose = [[ 1.0,  0.5],
               [-1.0,  1.0],
               [ 0.5, -0.5]]
```

Using `delta = [0.7, -0.8, 0.1]`:

```text
dL/dh
  = [0.7, -0.8, 0.1] * W_transpose
  = [1.55, -0.50]
```

That vector is the signal passed to whatever produced `h`. It says how changing each hidden feature would affect the loss through this linear output layer.

## 11. Continuing backward through an activation

Suppose an earlier layer computes:

```text
u = ReLU(a)
```

ReLU is:

```text
ReLU(a) = max(0, a)
```

Its derivative is 1 when `a > 0` and 0 when `a < 0` (at exactly zero, implementations choose a convention, commonly derivative 0). If the gradient arriving at `u` is `g`, then:

```text
dL/da = g * ReLU'(a)
```

Example:

```text
a = [-2, 3]
u = [ 0, 3]
g = [ 5, 4]
```

The first activation was shut off by ReLU, so its gradient is also shut off:

```text
dL/da = [5*0, 4*1] = [0, 4]
```

This illustrates how the simple `p - y` signal is transformed as it travels through earlier operations. Each layer applies its own local derivative.

## 12. Residual additions and shared inputs

If two paths are added:

```text
q = a + c
```

and the incoming gradient is `dL/dq = g`, then:

```text
dL/da = g
dL/dc = g
```

The gradient flows down both paths. More generally, if several paths use the same earlier activation, their gradient contributions are added together.

This is why backpropagation in a real network is not always one simple chain. It is a graph: the chain rule follows every path and sums contributions where paths meet.

## 13. Multiple examples in a batch

For a batch of `B` examples, each example has its own logits, probabilities, target, and `p-y` gradient. If the loss is the **mean** across examples, the gradients are averaged:

```text
batch loss = (L_1 + L_2 + ... + L_B) / B
```

Therefore each example's contribution is scaled by `1/B` before the weight gradients are combined. If a loss uses a sum instead of a mean, the gradients are summed and are typically `B` times larger than the corresponding mean-reduced gradients.

The same principle applies to batches of sequences or other collections of predictions: calculate the per-prediction error, apply the chosen reduction, then backpropagate the resulting scalar loss.

## 14. What backpropagation does not do

- It does not directly set logits to their ideal values. It calculates gradients that an optimizer uses to adjust parameters.
- It does not guarantee that one update will make the prediction correct. The learning rate may be small, and a parameter can affect many predictions.
- `p-y` is the gradient with respect to logits, not automatically the gradient with respect to every weight.
- The chain rule still has to carry the signal through the layers between a weight and the logits.
- A gradient describes a local direction near the current parameter values; it is not a promise about the effect of a large change.

## 15. The complete process in a compact sequence

```text
1. A network computes logits z.
2. Softmax converts z into probabilities p.
3. Cross-entropy compares p with target y and produces scalar loss L.
4. The derivative at the logits simplifies to delta = p - y.
5. The final linear layer uses delta to calculate gradients for W, b, and h.
6. The chain rule carries the hidden-state gradient into earlier layers.
7. Each operation applies its own derivative; branches add their gradient contributions.
8. The optimizer updates parameters using the calculated gradients.
```

The key simplification is worth remembering:

```text
softmax + cross-entropy -> dL/dlogits = p - y
```

It turns the output error into a direct comparison between what the model predicted and what the target says.
