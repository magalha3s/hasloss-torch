# HasLoss PyTorch
PyTorch implementations of Hassanat distance-based loss functions for binary
classification.
The losses are based on **"HasLoss: a novel Hassanat distance-based loss
functions for binary classification"** by Ahmad S. Tarawneh, published in
*Frontiers in Artificial Intelligence* (2026):
- Article: <https://www.frontiersin.org/journals/artificial-intelligence/articles/10.3389/frai.2025.1690830/full>
- DOI: <https://doi.org/10.3389/frai.2025.1690830>
- Citation: Tarawneh, A. S. (2026). HasLoss: a novel Hassanat distance-based loss
  functions for binary classification. *Frontiers in Artificial Intelligence*, 8,
  1690830. <https://doi.org/10.3389/frai.2025.1690830>
## Implemented losses
The package exports three symmetric Hassanat variants:
```python
from hasloss import HLinearLoss, HLogLoss, HQuadraticLoss
```
For a prediction $\hat y \in [0,1]$ and a target $y \in \{0,1\}$, let
$$
d = |\hat y-y|,
\qquad
D = 1+\max(\hat y,y,1-\hat y,1-y).
$$
The shared normalization term $D$ makes the loss symmetric by giving equal
error scaling to the positive and negative classes. The package does not clip
predictions or targets; callers should use probabilities or values in the
$[0,1]$ range and should apply `sigmoid` to logits before passing predictions.
### Linear loss
$$
\mathcal L_{\mathrm{linear}}(\hat y,y)
= \frac{|\hat y-y|}{D}.
$$

### Quadratic loss
$$
\mathcal L_{\mathrm{quadratic}}(\hat y,y)
= \frac{|\hat y-y|^2}{D}.
$$
The quadratic error term gives larger corrective gradients for larger
prediction errors.

### Logarithmic loss
Let $\epsilon$ be a small numerical-stability constant:
$$
\mathcal L_{\mathrm{log}}(\hat y,y)
=
\frac{-\log\left(1-|\hat y-y|+\epsilon\right)}{D}.
$$

## Optional centrality normalization
When `normalize=True`, every implemented loss additionally divides by
$$
N_{\mathrm{central}}(\hat y,y)
= 1+\left|\hat y-\tfrac12\right|
  +\left|y-\tfrac12\right|.
$$
Therefore, the unnormalized element-wise loss $\mathcal L$ becomes
$$
\mathcal L_{\mathrm{normalized}}(\hat y,y)
=
\frac{\mathcal L(\hat y,y)}
{N_{\mathrm{central}}(\hat y,y)}.
$$
This normalization emphasizes samples near the decision boundary.
## Reduction
Both `reduction="mean"` and `reduction="sum"` are supported.
$$
\mathcal L_{\mathrm{batch}}
=
\begin{cases}
\frac{1}{N}\displaystyle\sum_{i=1}^{N}
\mathcal L(\hat y_i,y_i),
& \text{reduction = mean},\\[6pt]
\displaystyle\sum_{i=1}^{N}
\mathcal L(\hat y_i,y_i),
& \text{reduction = sum}.
\end{cases}
$$
Invalid reduction names raise `ValueError`. Passing a non-boolean `normalize`
value raises `TypeError`.

## License
MIT. See [LICENSE](LICENSE).