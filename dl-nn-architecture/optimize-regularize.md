## 3. Optimization & Gradient Dynamics

Optimization hyperparameters control trajectory updates across the non-convex loss surface $\mathcal{L}(\theta)$.

### 3.1 Optimizer Algorithms & Internal Parameters

* **Stochastic Gradient Descent (`SGD`):**

$$v_{t+1} = \mu v_t + g_t, \quad \theta_{t+1} = \theta_t - \eta v_{t+1}$$

  * `lr` ($\eta$): Base step size.
  * `momentum` ($\mu \in [0, 1)$, typically `0.9`): Exponential moving average of past gradients accelerating traversal along consistent low-curvature directions.
  * `nesterov` (`True`/`False`): Evaluates gradients at lookahead parameters $\theta_t - \eta \mu v_t$, providing anticipatory damping around sharp curvature.

* **Adaptive Moment Estimation (`Adam`):**

$$m_t = \beta_1 m_{t-1} + (1 - \beta_1)g_t, \quad v_t = \beta_2 v_{t-1} + (1 - \beta_2)g_t^2$$

$$\theta_{t+1} = \theta_t - \frac{\eta}{\sqrt{\hat{v}_t} + \epsilon} \hat{m}_t$$

  * `betas` ($\beta_1, \beta_2$, default `(0.9, 0.999)`): First- and second-moment exponential decay rates. Lowering $\beta_2$ (e.g., `0.95`) adapts step scaling faster under non-stationary gradients.
  * `eps` ($\epsilon$, default `1e-8`): Numerical stability denominator; raised to `1e-6` or `1e-5` in `FP16` mixed precision to avoid division underflow.
  * `amsgrad` (`True`/`False`): Enforces $\hat{v}_t = \max(\hat{v}_{t-1}, \hat{v}_t)$ to guarantee monotonically non-increasing effective step sizes.

* **Decoupled Weight Decay Adam (`AdamW`):** Separates $L_2$ weight shrinkage ($\theta_{t+1} \leftarrow \theta_t - \eta \lambda \theta_t$) from adaptive gradient normalization, preventing large-gradient parameters from receiving diminished regularization.
* **`RMSprop`:** Divides learning rate by an exponentially weighted moving average of squared gradients (`alpha` smoothing factor, typically `0.99`).
* **`Adagrad`:** Accumulates un-decayed historical squared gradients; automatically anneals learning rates for frequent features in sparse feature spaces.
* **`Lion` (Evolved Sign Momentum):** Computes parameter updates via $\theta_{t+1} = \theta_t - \eta \cdot \text{sign}(\beta_1 m_{t-1} + (1 - \beta_1)g_t) - \eta \lambda \theta_t$. Reduces optimizer memory footprint by 50% (stores only first moment $m_t$) and requires a $3\times$–$10\times$ smaller learning rate than `AdamW`.
* **`L-BFGS`:** Limited-memory quasi-Newton method approximating the inverse Hessian matrix using the past `history_size` gradient differences. Optimal for deterministic full-batch optimization on low-parameter or physics-informed/quantum models.

### 3.2 Learning Rate Schedules

* **Linear / Cosine Warmup:** Linearly or trigonometrically increases $\eta_t$ from $\eta_{\text{init}} \approx 0$ to $\eta_{\max}$ over $T_{\text{warmup}}$ steps, preventing early adaptive variance instability when random initial weights yield large gradients.
* **Step / Multi-Step Decay:** Multiplies $\eta$ by decay factor $\gamma$ (e.g., $\gamma = 0.1$) every `step_size` epochs or at explicit epoch milestones $[E_1, E_2, \dots]$.
* **Exponential Decay:** $\eta_t = \eta_0 \gamma^t$, applying continuous geometric decay per step or epoch.
* **Cosine Annealing (`CosineAnnealingLR`):**

$$\eta_t = \eta_{\min} + \frac{1}{2}(\eta_{\max} - \eta_{\min})\left(1 + \cos\left(\frac{t}{T_{\max}}\pi\right)\right)$$

Provides smooth decay with slow initial reduction, rapid mid-training descent, and asymptotic stabilization near $\eta_{\min}$.

* **Cosine Annealing with Warm Restarts (`SGDR`):** Resets $\eta_t \leftarrow \eta_{\max}$ periodically every $T_0 \cdot T_{\text{mult}}^k$ epochs to escape sharp local minima.
* **One-Cycle Policy (`OneCycleLR`):** Jointly anneals learning rate upward to $\eta_{\max}$ during the initial `pct_start` (e.g., 30%) of training and downward to $\eta_{\max}/10^4$ afterward, while inversely cycling momentum between $\mu_{\max}$ and $\mu_{\min}$.
* **Metric-Driven Decay (`ReduceLROnPlateau`):** Monitors a validation metric and multiplies $\eta$ by `factor` when improvement stalls for `patience` epochs beyond `threshold`.

### 3.3 Gradient Control & Numerical Precision


* **Gradient Norm Clipping (`max_norm`):** Rescales the global gradient tensor $g \leftarrow g \cdot \frac{\tau}{\|g\|_2}$ whenever $\|g\|_2 > \tau$ (where $\tau$ is the `max_norm` threshold), preserving gradient direction while bounding step magnitude.
* **Gradient Value Clipping (`clip_value`):** Clamps individual gradient entries element-wise to $[-c, +c]$ (where $c$ is the `clip_value` bound).
* **Gradient Accumulation Steps ($K$):** Accumulates $\nabla_\theta \mathcal{L}$ across $K$ micro-batches of size $B_{\text{micro}}$ prior to invoking `optimizer.step()`, yielding an effective batch size $B_{\text{eff}} = K \cdot B_{\text{micro}}$ under constrained memory.
* **Numerical Precision Formats:**
  * `FP32` (IEEE 754 Single Precision): 1 sign, 8 exponent, 23 mantissa bits.
  * `FP16` (Half Precision): 1 sign, 5 exponent, 10 mantissa bits; narrow dynamic range requires dynamic loss scaling (`GradScaler`) to prevent gradient underflow.
  * `BF16` (Brain Floating Point): 1 sign, 8 exponent, 7 mantissa bits; matches `FP32` dynamic range without requiring loss scaling.

---

## 4. Regularization & Generalization Hyperparameters

Regularization constrains effective hypothesis capacity to minimize the generalization gap ($\mathcal{L}_{\text{val}} - \mathcal{L}_{\text{train}}$).

### 4.1 Explicit Norm Penalties

* **$L_2$ Regularization (Weight Decay, $\lambda_2$):** Adds $\frac{\lambda_2}{2}\|\theta\|_2^2$ to the objective, penalizing large parameter magnitudes and encouraging diffuse, low-norm weight distributions.
* **$L_1$ Regularization ($\lambda_1$):** Adds $\lambda_1 \|\theta\|_1$ to the objective, inducing exact parameter sparsity ($\theta_i = 0$) via constant subgradient shrinkage.
* **Elastic Net:** Combines both penalties: $\lambda_1 \|\theta\|_1 + \frac{\lambda_2}{2}\|\theta\|_2^2$.
* **Max-Norm Constraint ($c$):** Projects weight vectors onto an $L_2$ ball ($\|w\|_2 \le c$) after each update step, bounding weight growth independently of learning rate.

### 4.2 Stochastic Structural Regularizers

* **Inverted Dropout ($p \in [0, 1)$):** Samples a Bernoulli mask $m_i \sim \text{Bernoulli}(1 - p)$ during training and scales surviving activations by $\frac{1}{1 - p}$, maintaining identical expected activation magnitudes between training and deterministic inference ($p = 0$).
* 
* **Spatial Dropout (`Dropout2d`):** Drops entire feature maps/channels independently to prevent spatially correlated activations from bypassing regularization.
* 
* **DropConnect ($p$):** Applies Bernoulli masking directly to weight matrix entries $W_{ij}$ rather than layer outputs.
* 
* **Stochastic Depth (`DropPath`, $p$):** Drops entire residual branches $f_l(x_l)$ with probability $p$ per sample during training, scaling active branches by $\frac{1}{1-p}$.
* 
* **Additive Gaussian Noise ($\sigma$):** Injects isotropic noise $\epsilon \sim \mathcal{N}(0, \sigma^2 I)$ into input features or latent representations during training.

### 4.3 Target & Trajectory Regularizers

* **Label Smoothing ($\epsilon \in [0, 1)$):** Replaces hard one-hot targets $y_c \in \{0, 1\}$ with soft targets $\tilde{y}_c = (1 - \epsilon)y_c + \frac{\epsilon}{C}$, preventing unbounded logit growth and overconfident probability calibration.
* 
* **Early Stopping:** Halts optimization when validation loss fails to improve by at least `min_delta` over `patience` consecutive epochs, restoring checkpoint parameters $\theta^*$ corresponding to optimal validation performance.
* 
* **Stochastic Weight Averaging (SWA):** Computes an equal arithmetic average of model weights sampled along the optimization trajectory during the final phase of training, converging to wider, flatter minima in loss space.
* 
* **Exponential Moving Average (EMA) of Weights:** Maintains shadow parameters $\theta_{\text{EMA}}^{(t)} = \beta \theta_{\text{EMA}}^{(t-1)} + (1 - \beta)\theta^{(t)}$ (typically $\beta \in [0.99, 0.9999]$) used exclusively at evaluation time.
