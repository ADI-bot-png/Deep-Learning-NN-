## 2. Objective & Loss Function Hyperparameters

Loss functions define the scalar differentiable objective $\mathcal{L}(\hat{y}, y)$ minimized during optimization.

### 2.1 Classification Objectives

* **Binary Cross-Entropy with Logits (`BCEWithLogitsLoss`):**

$$\mathcal{L} = -\left[ w_{\text{pos}} \cdot y \log \sigma(z) + (1 - y) \log(1 - \sigma(z)) \right]$$

Combines `Sigmoid` and binary cross-entropy into a single log-sum-exp stabilized operation. Hyperparameter `pos_weight` ($w_{\text{pos}}$) scales positive-class gradients to counteract class imbalance.

* **Categorical Cross-Entropy (`CrossEntropyLoss`):**

$$\mathcal{L} = -\sum_{c=1}^{C} w_c \cdot y_c \log \frac{e^{z_c}}{\sum_{j=1}^{C} e^{z_j}}$$

Hyperparameters: class `weight` vector $w_c$, `label_smoothing` ($\epsilon$), and `ignore_index` (excludes padding/masked tokens from loss computation).

* **Focal Loss:**

$$\mathcal{L}_{\text{focal}}(p_t) = -\alpha_t (1 - p_t)^\gamma \log(p_t)$$

Hyperparameters: focusing parameter $\gamma \ge 0$ (suppresses loss contribution from well-classified easy examples where $p_t \to 1$) and balancing factor $\alpha_t$. Designed for extreme foreground-background class imbalance.

* **Multi-Margin / Hinge Loss:**

$$\mathcal{L} = \frac{1}{C} \sum_{j \ne y} \max(0, \Delta - z_y + z_j)^p$$

Enforces a geometric margin $\Delta$ between the ground-truth class logit $z_y$ and competing logits $z_j$ ($p = 1$ linear hinge, $p = 2$ squared hinge).

### 2.2 Regression Objectives

* **Mean Squared Error (`MSE` / $L_2$ Loss):** $\mathcal{L} = \frac{1}{N}\sum_{i=1}^N (y_i - \hat{y}_i)^2$. Yields linear gradients proportional to error magnitude; highly sensitive to outliers.
* **Mean Absolute Error (`MAE` / $L_1$ Loss):** $\mathcal{L} = \frac{1}{N}\sum_{i=1}^N |y_i - \hat{y}_i|$. Outlier-robust median estimator; exhibits constant gradient magnitude $\pm 1$, requiring learning rate decay near convergence.
* **Huber Loss (`SmoothL1Loss`):**

$$\mathcal{L}_\delta(e) = \begin{cases} \frac{1}{2}e^2 & \text{if } |e| \le \delta \\ \delta(|e| - \frac{1}{2}\delta) & \text{if } |e| > \delta \end{cases}, \quad e = y - \hat{y}$$

Hyperparameter $\delta$ sets the transition threshold between quadratic smoothness near zero and linear outlier robustness for large errors.

* **Log-Cosh Loss:** $\mathcal{L} = \sum_{i=1}^N \ln(\cosh(\hat{y}_i - y_i))$. Twice-differentiable everywhere while approximating $L_2$ for small errors and $L_1$ for large errors.

### 2.3 Metric & Contrastive Objectives

* **Cosine Embedding Loss:** Maximizes $\cos(\theta)$ for positive pairs ($y = 1$) and penalizes $\max(0, \cos(\theta) - \text{margin})$ for negative pairs ($y = -1$).
* **Triplet Margin Loss:** $\mathcal{L} = \max(d(a, p) - d(a, n) + \text{margin}, 0)$, enforcing relative distance separation between Anchor ($a$), Positive ($p$), and Negative ($n$) embeddings.
* **InfoNCE / NT-Xent Contrastive Loss:**

$$\mathcal{L} = -\log \frac{\exp(\text{sim}(z_i, z_j)/\tau)}{\sum_{k=1}^{2N} \mathbb{I}_{[k \ne i]} \exp(\text{sim}(z_i, z_k)/\tau)}$$

Parameterized by temperature $\tau$, governing hardness weighting of negative samples.

---
