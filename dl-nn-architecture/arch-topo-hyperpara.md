## 1. Architectural & Topological Hyperparameters

Architectural hyperparameters define the static structure, connectivity graph, and mathematical operators of a neural network prior to parameter initialization and optimization.

### 1.1 Structural Dimensions & Graph Topology

* **Network Depth ($L$):** The total count of sequential parameterized transformations from input $x_0$ to output $x_L$. Depth governs the hierarchical abstraction capacity of the model: shallow networks ($L \le 3$) approximate low-order feature interactions efficiently, whereas deep networks ($L \gg 10$) compose low-level features into high-order representations at the cost of increased susceptibility to vanishing or exploding gradients.
* **Layer Width ($d_{\text{model}}, d_{\text{hidden}}$):** The dimensionality of the latent feature space output by a layer.
  * **Expansion Ratio ($d \rightarrow k \cdot d \rightarrow d$, where $k > 1$):** Temporarily projects representations into a higher-dimensional latent space (commonly $k = 4$ in Transformer feed-forward networks and inverted residual blocks) to enable linear separability of entangled features before projecting back to the residual stream dimension.
  * **Bottleneck Ratio ($d \rightarrow d/k \rightarrow d$, where $k > 1$):** Compresses high-dimensional inputs into a compact latent manifold, enforcing dimensionality reduction, noise suppression, and parameter efficiency.
* **Branching Factor ($K$):** The number of parallel computational sub-graphs operating concurrently on an input tensor (e.g., multi-branch residual petals, multi-head self-attention heads, or grouped convolutions). Parallel branching allows distinct sub-networks to specialize in orthogonal feature subspaces without increasing sequential depth.
* **Connectivity & Routing Topologies:**
  * **Sequential Feedforward:** $x_{l+1} = f_l(x_l)$. Information flows strictly linearly without bypass paths.
  * **Additive Residual (Skip) Connection:** $x_{l+1} = x_l + f_l(x_l)$. Establishes an identity gradient highway ($\frac{\partial x_{l+1}}{\partial x_l} = I + \frac{\partial f_l}{\partial x_l}$), ensuring uninterrupted backward gradient propagation across arbitrary depths.
  * **Concatenative Dense Connection:** $x_{l+1} = [x_0, x_1, \dots, x_l, f_l(x_l)]$. Preserves explicit feature reuse across all preceding layers at the expense of linearly growing channel dimensions.
  * **Gated Residual / Highway Routing:** $x_{l+1} = g(x_l) \odot f_l(x_l) + (1 - g(x_l)) \odot x_l$, where $g(x_l) = \sigma(W_g x_l + b_g) \in [0, 1]^d$. Dynamically modulates information flow per feature dimension.
  * **Residual Scaling Factor ($\alpha$):** $x_{l+1} = x_l + \alpha f_l(x_l)$, where $\alpha \in (0, 1]$. Scales branch variance prior to summation to prevent activation magnitude explosion in high-branching or ultra-deep architectures.
* **Additive Bias (`use_bias` $\in \{\text{True}, \text{False}\}$):** The translation vector $b$ in the affine transformation $z = Wx + b$. Disabled (`False`) when a layer is immediately followed by an affine normalization layer (`BatchNorm`, `LayerNorm`), as mean-centering mathematically cancels any constant additive offset.

### 1.2 Complete Taxonomy of Activation Functions

Non-linear activation functions break affine linearity between stacked transformations, enabling universal function approximation.

#### A. Piecewise Linear Activations

* **Rectified Linear Unit (`ReLU`):**

$$f(x) = \max(0, x)$$

Introduces sparsity by zeroing negative activations and maintains a constant unit gradient ($\nabla_x f(x) = 1$) for $x > 0$. Susceptible to the **Dying ReLU** phenomenon when large negative bias updates push all inputs into the zero-gradient region ($x \le 0$).

* **Leaky ReLU (`LeakyReLU`):**

$$f(x) = \max(\alpha x, x), \quad \alpha \in (0, 1)$$

Assigns a small non-zero slope (typically $\alpha = 0.01$ or $0.2$) for $x < 0$, guaranteeing non-zero gradient flow and preventing permanent neuron deactivation.

* **Parametric ReLU (`PReLU`):**

$$f(x_i) = \max(a_i x_i, x_i)$$

Treats the negative slope $a_i$ as a learnable parameter optimized via backpropagation (either shared across layers or learned independently per channel).

* **Randomized Leaky ReLU (`RReLU`):** Samples the negative slope $\alpha \sim \mathcal{U}(l, u)$ stochastically during training steps as an implicit regularizer, fixing $\alpha = \frac{l+u}{2}$ deterministically during inference.

* **Bounded ReLU (`ReLU6` / `Hardtanh`):**

$$f(x) = \min(\max(0, x), 6)$$

Caps upper activation magnitudes to preserve numerical precision under low-bit fixed-point quantization (e.g., `INT8` inference).

#### B. Smooth Non-Monotonic Activations

* **Gaussian Error Linear Unit (`GELU`):**

$$f(x) = x \cdot \Phi(x) = \frac{1}{2}x \left(1 + \text{erf}\left(\frac{x}{\sqrt{2}}\right)\right)$$

Weights inputs stochastically by their percentile under a standard Gaussian distribution. Exhibits smooth curvature around the origin and non-monotonic negative values, serving as the standard activation in Transformer architectures.

* **Sigmoid Linear Unit (`SiLU` / `Swish`):**

$$f(x) = x \cdot \sigma(\beta x) = \frac{x}{1 + e^{-\beta x}}$$

A smooth, self-gated activation function that prevents abrupt gradient discontinuities and consistently outperforms `ReLU` in deep convolutional backbones.

* **`Mish`:**

$$f(x) = x \cdot \tanh(\ln(1 + e^x))$$

Provides infinite differentiability ($C^\infty$ smoothness), bounded below ($\approx -0.31$) and unbounded above, improving gradient propagation in deep residual networks.

#### C. Exponential & Self-Normalizing Activations

* **Exponential Linear Unit (`ELU`):**

$$f(x) = \begin{cases} x & \text{if } x > 0 \\ \alpha(e^x - 1) & \text{if } x \le 0 \end{cases}$$

Saturates smoothly to $-\alpha$ for negative inputs, shifting mean unit activations closer to zero and reducing bias shift effects.

* **Scaled Exponential Linear Unit (`SELU`):**

$$f(x) = \lambda \begin{cases} x & \text{if } x > 0 \\ \alpha(e^x - 1) & \text{if } x \le 0 \end{cases}, \quad \lambda \approx 1.0507, \; \alpha \approx 1.6733$$

Induces fixed-point self-normalization (converging toward $\mu = 0, \sigma^2 = 1$ across layers) without explicit normalization layers, strictly requiring `LeCun Normal` initialization and `AlphaDropout`.

#### D. Bounded Sigmoidal & Probability Transformations

* **Logistic Sigmoid ($\sigma$):**

$$\sigma(x) = \frac{1}{1 + e^{-x}} \in (0, 1)$$

Maps real-valued logits onto probabilities; primarily used for binary classification heads and multiplicative gating mechanisms. Saturated tails ($|x| > 4$) produce near-zero gradients ($\sigma'(x) \le 0.25$).

* **Hyperbolic Tangent (`Tanh`):**

$$\tanh(x) = \frac{e^x - e^{-x}}{e^x + e^{-x}} \in (-1, 1)$$

Zero-centered bounded activation; standard in recurrent architectures and continuous feature-to-angle mappings (e.g., scaling classical features into $[-\pi, \pi]$ for parameterized quantum circuits).

* **`Softplus`:**

$$f(x) = \ln(1 + e^x) \in (0, \infty)$$

Smooth, strictly positive approximation of `ReLU`, used when modeling strictly positive continuous parameters (such as variance or scale parameters in probabilistic outputs).

* **Temperature-Scaled `Softmax`:**

$$\text{Softmax}(z_i; T) = \frac{e^{z_i / T}}{\sum_{j=1}^{C} e^{z_j / T}}$$

Normalizes a $C$-dimensional logit vector into a valid categorical probability simplex. **Temperature ($T > 0$)** controls distribution entropy: $T \to 0^+$ concentrates probability mass onto $\arg\max(z)$ (low entropy), whereas $T > 1$ flattens the distribution toward uniformity (high entropy, used in knowledge distillation).

#### E. Gated Linear Unit (GLU) Variants

* **`GLU` / `SwiGLU` / `GEGLU`:**

$$\text{SwiGLU}(x) = (xW_1 + b_1) \odot \text{SiLU}(xW_2 + b_2)$$

Splits the affine projection into a value path and a non-linear gating path combined via Hadamard (element-wise) multiplication ($\odot$). When replacing a standard two-layer MLP, hidden width is typically scaled by $\frac{2}{3}$ to maintain constant parameter and FLOP counts.

### 1.3 Complete Taxonomy of Normalization Layers

Normalization layers stabilize training dynamics by controlling first- and second-order activation statistics across layers.

* **Batch Normalization (`BatchNorm`):** Computes mean $\mu_B$ and variance $\sigma_B^2$ across the mini-batch dimension per channel:

$$\hat{x} = \frac{x - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}}, \quad y = \gamma \hat{x} + \beta$$

  * **Key Hyperparameters:** `momentum` (exponential moving average decay for inference statistics, typically `0.1`), `eps` ($\epsilon = 10^{-5}$), `affine` (`True`/`False` for learnable scale $\gamma$ and shift $\beta$).
  * **Constraint:** Degrades severely at small mini-batch sizes ($B < 8$) due to noisy batch statistics.

* **Layer Normalization (`LayerNorm`):** Computes $\mu$ and $\sigma^2$ across the feature dimension independently for each sample. Invariant to mini-batch size; standard in sequence models, Transformers, and multi-branch residual architectures.

* **Root Mean Square Normalization (`RMSNorm`):**

$$\hat{x} = \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^d x_i^2 + \epsilon}} \odot \gamma$$

Eliminates mean-centering and bias parameters, reducing computational overhead while preserving scale invariance.

* **Instance Normalization (`InstanceNorm`):** Normalizes across spatial dimensions $(H, W)$ independently per sample and per channel. Removes sample-specific contrast/style statistics.

* **Group Normalization (`GroupNorm`):** Partitions $C$ channels into $G$ groups (`num_groups`, e.g., $G = 8, 16, 32$) and normalizes within each group per sample. Interpolates between `LayerNorm` ($G = 1$) and `InstanceNorm` ($G = C$).

* **Weight Normalization (`WeightNorm`):** Reparameterizes weight vectors as $w = \frac{g}{\|v\|_2} v$, decoupling Euclidean norm $g$ from direction $v$.

* **Spectral Normalization (`SpectralNorm`):** Normalizes weight matrices by their largest singular value $\sigma_{\max}(W)$:

$$W_{\text{SN}} = \frac{W}{\sigma_{\max}(W)}$$

Enforces a strict 1-Lipschitz continuity bound ($\|f(x_1) - f(x_2)\|_2 \le \|x_1 - x_2\|_2$), preventing gradient explosion and stabilizing adversarial training.

* **Normalization Placement:**
  * **Post-Norm:** $x_{l+1} = \text{Norm}(x_l + f_l(x_l))$.
  * **Pre-Norm:** $x_{l+1} = x_l + f_l(\text{Norm}(x_l))$. Preserves an unnormalized identity skip path, enabling stable convergence in deep networks without aggressive learning rate warmup.

### 1.4 Weight Initialization Schemes

Initialization defines the initial statistical distribution of parameters $W^{(0)}$ to maintain constant activation and gradient variance across depth.

* **Zero / Constant Initialization:** Sets $W^{(0)} = c$. Forbidden for hidden weight matrices due to exact gradient symmetry across units; valid for additive biases and terminal skip-branch gates (initializing residual branches as identity mappings).
* **Xavier (Glorot) Initialization:**

$$W \sim \mathcal{U}\left(-\sqrt{\frac{6}{n_{\text{in}} + n_{\text{out}}}}, \sqrt{\frac{6}{n_{\text{in}} + n_{\text{out}}}}\right) \quad \text{or} \quad \mathcal{N}\left(0, \frac{2}{n_{\text{in}} + n_{\text{out}}}\right)$$

Preserves forward and backward variance for linear and symmetric saturating activations (`Tanh`, `Sigmoid`).

* **Kaiming (He) Initialization:**

$$W \sim \mathcal{N}\left(0, \frac{2}{n_{\text{in}}}\right) \text{ (fan-in)} \quad \text{or} \quad \mathcal{N}\left(0, \frac{2}{n_{\text{out}}}\right) \text{ (fan-out)}$$

Compensates for the 50% variance reduction caused by `ReLU` zeroing negative half-spaces.

* **LeCun Initialization:** $W \sim \mathcal{N}(0, \frac{1}{n_{\text{in}}})$. Required mathematical pairing for `SELU` self-normalizing architectures.
* **Orthogonal Initialization:** Constructs $W^{(0)}$ via QR or SVD decomposition of a random Gaussian matrix such that $W^T W = I$. Preserves exact $L_2$ norms of activation and gradient vectors across repeated matrix multiplications.

### 1.5 Domain-Specific Structural Hyperparameters

* **Convolutional Operators (`Conv1d` / `Conv2d` / `Conv3d`):**
  * `kernel_size` ($k$): Spatial receptive field dimensions (e.g., $1\times 1$ pointwise channel mixing, $3\times 3$ local spatial filtering).
  * `stride` ($s$): Step size of kernel traversal; $s > 1$ performs spatial downsampling by factor $s$.
  * `padding` ($p$): Border zero-padding preserving spatial dimensions (`same` padding: $p = \lfloor k/2 \rfloor$).
  * `dilation` ($d$): Spacing between kernel elements; expands effective receptive field to $k + (k-1)(d-1)$ without increasing parameter count.
  * `groups` ($g$): Partitions input/output channels into $g$ isolated convolutional paths ($g = C_{\text{in}}$ yields Depthwise Convolution).
* **Pooling Operators:** `MaxPool` (extracts maximum activation per window), `AvgPool` (computes spatial mean), `AdaptiveAvgPool` (dynamically computes kernel/stride to output exact target dimensions $(H_{\text{out}}, W_{\text{out}})$).
* **Self-Attention Mechanisms:** `num_heads` ($h$), `head_dim` ($d_k = d_{\text{model}} / h$), `attn_dropout`, positional encoding scheme (`Sinusoidal`, `Learned Absolute`, `RoPE` Rotary Position Embedding, `ALiBi` Attention with Linear Biases), and `causal_mask`.
* **Recurrent Layers (`RNN` / `LSTM` / `GRU`):** `hidden_size`, `num_layers`, `bidirectional` (`True`/`False`), and `recurrent_dropout`.

---
