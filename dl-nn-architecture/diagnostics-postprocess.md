
## 6. Complete Evaluation & Diagnostic Metrics Dictionary

Quantitative metrics evaluating predictive accuracy, probability calibration, ranking discrimination, and computational efficiency.

### 6.1 Confusion Matrix & Threshold-Dependent Classification Metrics

Given True Positives ($TP$), True Negatives ($TN$), False Positives ($FP$), and False Negatives ($FN$):

* **Accuracy:**

$$\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}$$

* **Balanced Accuracy:**

$$\text{Balanced Accuracy} = \frac{1}{2}\left(\frac{TP}{TP + FN} + \frac{TN}{TN + FP}\right)$$

Arithmetic mean of class-wise recalls; eliminates majority-class bias.

* **Precision (Positive Predictive Value, PPV):**

$$\text{Precision} = \frac{TP}{TP + FP}$$

* **Recall (Sensitivity / True Positive Rate, TPR):**

$$\text{Recall} = \frac{TP}{TP + FN}$$

* **Specificity (True Negative Rate, TNR):**

$$\text{Specificity} = \frac{TN}{TN + FP}$$

* **$F_1$-Score & Generalized $F_\beta$-Score:**

$$F_\beta = (1 + \beta^2) \frac{\text{Precision} \cdot \text{Recall}}{(\beta^2 \cdot \text{Precision}) + \text{Recall}}$$

Harmonic mean weighting Recall $\beta$ times as heavily as Precision ($F_1$ sets $\beta = 1$).

* **Matthews Correlation Coefficient (MCC):**

$$\text{MCC} = \frac{TP \cdot TN - FP \cdot FN}{\sqrt{(TP+FP)(TP+FN)(TN+FP)(TN+FN)}} \in [-1, +1]$$

Balanced correlation measure incorporating all four confusion matrix entries; achieves high values ($+1$) only when predictive performance is simultaneously strong across both positive and negative classes.

* **Cohen's Kappa ($\kappa$):**

$$\kappa = \frac{p_o - p_e}{1 - p_e}$$

Quantifies inter-annotator/model agreement $p_o$ corrected for random chance agreement $p_e$.

* **Multi-Class Aggregation Schemes:**
  * `Micro`: Pools global $TP, FP, FN$ across all classes prior to computation (equivalent to overall accuracy in single-label multi-class classification).
  * `Macro`: Computes per-class metric independently and takes an unweighted mean across $C$ classes (weights rare and frequent classes identically).
  * `Weighted`: Computes per-class metric weighted by ground-truth class support $N_c / N$.

### 6.2 Threshold-Independent & Probability Calibration Metrics

* **ROC-AUC (Area Under Receiver Operating Characteristic Curve):** Integral of $\text{TPR}(\tau)$ against $\text{FPR}(\tau) = \frac{FP}{FP + TN}$ across all decision thresholds $\tau \in [0, 1]$. Represents the probability that a randomly chosen positive instance ranks higher than a randomly chosen negative instance ($0.5$ = random, $1.0$ = perfect).
* **PR-AUC (Area Under Precision-Recall Curve / Average Precision):** Integral of $\text{Precision}(\tau)$ against $\text{Recall}(\tau)$. Sensitive to class prevalence and false-positive rate under severe class imbalance where ROC-AUC becomes overly optimistic.
* **Log-Loss (Negative Log-Likelihood):** Evaluates proper scoring rule probability accuracy; approaches $\infty$ for confident incorrect predictions.
* **Brier Score:**

$$\text{Brier} = \frac{1}{N}\sum_{i=1}^{N}\sum_{c=1}^{C} (p_{ic} - y_{ic})^2 \in [0, 2]$$

Mean squared error between predicted probability vectors and ground-truth one-hot indicators.

* **Expected Calibration Error (ECE):** Partitions predictions into $M$ confidence bins $B_m$ and computes weighted absolute discrepancy between bin accuracy and mean predicted confidence:

$$\text{ECE} = \sum_{m=1}^{M} \frac{|B_m|}{N} \left|\text{acc}(B_m) - \text{conf}(B_m)\right|$$

### 6.3 Continuous Regression Metrics

* **MAE:** $\frac{1}{N}\sum |y_i - \hat{y}_i|$ (scale-dependent, linear error weighting).
* **RMSE:** $\sqrt{\frac{1}{N}\sum (y_i - \hat{y}_i)^2}$ (scale-dependent, penalizes high-variance residuals).
* **Coefficient of Determination ($R^2$):**

$$R^2 = 1 - \frac{\sum_{i=1}^{N}(y_i - \hat{y}_i)^2}{\sum_{i=1}^{N}(y_i - \bar{y})^2} \in (-\infty, 1]$$

Proportion of target variance explained relative to a constant mean predictor ($R^2 = 0$).

* **Symmetric Mean Absolute Percentage Error (sMAPE):**

$$\text{sMAPE} = \frac{100\%}{N}\sum_{i=1}^{N} \frac{|y_i - \hat{y}_i|}{(|y_i| + |\hat{y}_i|)/2}$$

### 6.4 Computational Systems & Internal Training Diagnostics

* **Parameter Counts:** Total parameters vs. active trainable parameters (`requires_grad=True`).
* **Computational Complexity:** FLOPs (Floating Point Operations) and MACs (Multiply-Accumulate Operations) per forward pass.
* **Runtime Profiling:** Inference latency ($\text{ms/sample}$ at batch size 1), throughput ($\text{samples/sec}$ at optimal batch size), and peak VRAM/RAM allocation ($\text{MB}$).
* **Layer-Wise Gradient Norms ($\|\nabla_{W_l}\mathcal{L}\|_2$):** Tracks signal propagation health across depth; decaying norms toward early layers indicate vanishing gradients, while diverging norms indicate gradient explosion.
* **Activation Sparsity / Dead Unit Ratio:** Fraction of units exhibiting identically zero activation across an evaluation pass.
* **Parameter Update Ratio:** $\frac{\|\Delta W_l\|_2}{\|W_l\|_2}$, measuring relative step magnitude per optimization iteration (well-conditioned updates typically reside near $10^{-3}$).

---

## 7. Hyperparameter Search & Experimental Design Methodologies

Systematic frameworks for exploring hyperparameter configuration spaces $\Lambda$.

* **Controlled Ablation Study:** Isolates causal impact by modifying or disabling a single architectural component or curriculum stage relative to a fixed baseline while holding random seeds and data splits invariant.
* **Exhaustive Grid Search:** Evaluates the Cartesian product of discrete hyperparameter value sets $\Lambda_1 \times \Lambda_2 \times \dots \times \Lambda_k$. Scales exponentially ($\mathcal{O}(V^k)$) with dimensionality.
* **Random Search:** Draws independent configurations from prior probability distributions (e.g., log-uniform sampling across orders of magnitude for $\eta$ and $\lambda$). Achieves superior effective coverage over low-dimensional active subspaces compared to Grid Search under identical compute budgets.
* **Sequential Model-Based Bayesian Optimization (TPE / Gaussian Processes):** Models the posterior objective surface $P(\text{score} \mid \lambda)$ from prior evaluations and selects subsequent trials maximizing an acquisition function such as **Expected Improvement (EI)**.
* **Multi-Fidelity Bandits (`Successive Halving` / `Hyperband` / `ASHA`):** Allocates minimal initial training budgets ($r_{\min}$) across a wide population of configurations, pruning the lowest-performing fraction ($1 - 1/\eta$) at geometric rungs and advancing top performers to full training horizons.
* **Population-Based Training (PBT):** Evolutionary online optimization training $P$ models concurrently; periodically replaces underperforming checkpoints with weights cloned from top performers while perturbing hyperparameters dynamically mid-training.

---

## 8. Post-Training Compression & Deployment Hyperparameters

Transformations applied post-convergence to optimize model footprint and execution latency.

* **Post-Training Quantization (PTQ) & Quantization-Aware Training (QAT):** Maps continuous `FP32` weights and activations onto low-bit integer representations (`INT8`, `INT4`) via scale factor $S$ and zero-point offset $Z$: $q = \text{round}(x / S) + Z$. QAT simulates quantization rounding noise via Straight-Through Estimators (STE) during fine-tuning to recover accuracy degradation.
* **Magnitude & Structured Pruning:**
  * **Unstructured Pruning:** Zeroes individual weight entries below threshold $\tau$ to induce sparse weight matrices (`sparsity_ratio`).
  * **Structured Pruning:** Removes entire neurons, channels, or parallel branches based on $L_1$/$L_2$ filter norms or Taylor sensitivity criteria, yielding dense smaller matrices with direct hardware speedup.
* **Knowledge Distillation (KD):** Trains a compact Student network $f_S$ to minimize a convex combination of ground-truth hard cross-entropy and Kullback-Leibler (KL) divergence against Teacher logits $z_T$ softened at Temperature $T$:

$$\mathcal{L}_{\text{KD}} = (1 - \alpha)\mathcal{L}_{\text{CE}}(y, \sigma(z_S)) + \alpha T^2 \cdot D_{\text{KL}}\left(\text{Softmax}\left(\frac{z_T}{T}\right) \;\middle\|\; \text{Softmax}\left(\frac{z_S}{T}\right)\right)$$
