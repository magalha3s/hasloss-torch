# HasLoss PyTorch

PyTorch implementations of Hassanat distance-based loss functions for binary classification.

The losses are based on the paper:

**"HasLoss: a novel Hassanat distance-based loss functions for binary classification"**

By Ahmad S. Tarawneh, published in *Frontiers in Artificial Intelligence* (2026).

**Article:** https://www.frontiersin.org/journals/artificial-intelligence/articles/10.3389/frai.2025.1690830/full

**DOI:** https://doi.org/10.3389/frai.2025.1690830

## Implemented losses

The package exports three symmetric Hassanat loss variants:

```python
from hasloss import HLinearLoss, HLogLoss, HQuadraticLoss
```

For a prediction $\hat{y}$ between 0 and 1 and a binary target $y$, define:

```math
d = |\hat{y}-y|
```

```math
D = 1+\max(\hat{y},y,1-\hat{y},1-y)
```

The shared normalization term $D$ makes the loss symmetric by providing equal error scaling to the positive and negative classes.

The package does not clip predictions or targets. Callers should use probabilities or values in the $[0,1]$ range and apply `sigmoid` to logits before passing predictions.

### Linear loss

The linear loss is defined as:

```math
\mathcal{L}_{\mathrm{linear}}(\hat{y},y)
=
\frac{|\hat{y}-y|}{D}
```

### Quadratic loss

The quadratic loss is defined as:

```math
\mathcal{L}_{\mathrm{quadratic}}(\hat{y},y)
=
\frac{|\hat{y}-y|^2}{D}
```

The quadratic error term gives larger corrective gradients for larger prediction errors.

### Logarithmic loss

Let $\epsilon$ be a small numerical-stability constant.

The logarithmic loss is defined as:

```math
\mathcal{L}_{\mathrm{log}}(\hat{y},y)
=
\frac{-\log(1-|\hat{y}-y|+\epsilon)}{D}
```

## Optional centrality normalization

When `normalize=True`, every implemented loss additionally divides by the centrality normalization term:

```math
N_{\mathrm{central}}(\hat{y},y)
=
1+
\left|\hat{y}-\frac{1}{2}\right|
+
\left|y-\frac{1}{2}\right|
```

Therefore, the unnormalized element-wise loss $\mathcal{L}$ becomes:

```math
\mathcal{L}_{\mathrm{normalized}}(\hat{y},y)
=
\frac{\mathcal{L}(\hat{y},y)}
{N_{\mathrm{central}}(\hat{y},y)}
```

This normalization emphasizes samples near the decision boundary.

## Reduction

Both `reduction="mean"` and `reduction="sum"` are supported.

For a batch of $N$ samples, the batch loss is calculated as:

```math
\mathcal{L}_{\mathrm{batch}}
=
\begin{cases}
\displaystyle
\frac{1}{N}\sum_{i=1}^{N}
\mathcal{L}(\hat{y}_i,y_i),
& \text{if reduction = mean}
\\[10pt]
\displaystyle
\sum_{i=1}^{N}
\mathcal{L}(\hat{y}_i,y_i),
& \text{if reduction = sum}
\end{cases}
```

Invalid reduction names raise `ValueError`.

Passing a non-boolean `normalize` value raises `TypeError`.

## License

MIT License. See [LICENSE](LICENSE).