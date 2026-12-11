# Cheatsheet: Part 9, Architectures and generative models

## Formulas (all symbols defined)
- **Convolution**: Y[o,i,j] = b[o] + Σ_{c,u,v} W[o,c,u,v] X[c, i·s + u·d, j·s + v·d]; output size floor((n + 2p − d(k − 1) − 1)/s) + 1; parameters O·C·k² + O. Receptive field: r ← r + (k − 1)·j, j ← j·s. (O output channels, C input channels, k kernel, s stride, d dilation, p padding.)
- **Residual block**: y = σ(F(x) + S(x)); ∂x_L/∂x_l = I + (terms from the blocks).
- **RNN/LSTM/GRU**: h_t = tanh(x_t W_ihᵀ + h_{t-1} W_hhᵀ + b); LSTM c_t = f ⊙ c_{t-1} + i ⊙ g, h_t = o ⊙ tanh(c_t); GRU h_t = (1 − z) ⊙ n + z ⊙ h_{t-1}.
- **Attention**: Attention(Q, K, V) = softmax(Q Kᵀ / √d_k) V; cost O(T²·d) per head. Parameters per encoder layer ≈ 4E² + 2·E·d_ff.
- **Post-LN**: x ← LN(x + f(x)); **Pre-LN**: x ← x + f(LN(x)) plus a final LN.
- **VAE**: ELBO = E_q[log p(x | z)] − KL(q(z | x) ‖ p(z)); for q = N(μ, σ²), p = N(0, 1), KL = ½(μ² + σ² − 1 − log σ²) per dimension; z = μ + σε.
- **GAN**: min_G max_D E log D(x) + E log(1 − D(G(z))); D* = p_data/(p_data + p_g); the generator then minimises −log 4 + 2·JSD(p_data‖p_g).
- **Flows**: log p_X(x) = log p_Z(f(x)) + log |det J_f(x)|; affine coupling log det = Σ s.
- **Diffusion**: x_t = √ᾱ_t x_0 + √(1 − ᾱ_t) ε, ᾱ_t = Π(1 − β_s); loss E‖ε − ε_θ(x_t, t)‖²; sample x_{t−1} = (x_t − β_t/√(1 − ᾱ_t) ε_θ)/√α_t + σ_t z (σ_t² = β_t, z = 0 at t = 1).
- **Flow matching**: path x_t = (1 − t)x₀ + t x₁, loss E‖v_θ(x_t, t) − (x₁ − x₀)‖²; v*(x, 0) = E[x₁] − x.
- **GCN**: H' = σ(Â H W + b), Â = D̃^(-1/2)(A + I)D̃^(-1/2).
- **SSM**: x' = Ax + Bu, y = Cx + Du; Ā = exp(ΔA), B̄ = A⁻¹(exp(ΔA) − I)B; kernel K_j = C Ā^j B̄.

## Use X when
- Images: CNNs; stack 3×3 kernels over large ones; global average pooling over huge dense heads; residual connections for depth.
- Sequences with long-range dependencies: Transformers (attention); RNNs need a forget gate near 1 (positive forget-gate bias) and gradient clipping against explosion.
- Pre-LN for deep Transformers (more stable). Training uses teacher forcing on the target shifted right.
- Embeddings: judge them with a linear probe, k-NN, few labels. Contrastive learning (NT-Xent/InfoNCE) when no labels.
- Generative: VAE for a sampleable latent with a bound; diffusion or flow matching for image quality; flows (and CNFs trained by flow matching) for exact density; GANs when sample sharpness matters and instability is tolerable.
- Long sequences with constant-memory generation: SSMs (convolution view to train, recurrence to generate; parallel scan for Mamba).
- Graph data: GNNs; GIN for maximum 1-WL power; sum aggregation if neighbour counts matter.
- Capstone method: splits, baselines, overfit one batch, learning rate, first run, ablations, final test, error analysis.

## Pitfalls
- Scale by √d_k so softmax does not saturate; conventions for mask True differ between PyTorch APIs.
- RNN gradients over long gaps vanish or explode exponentially.
- Too much KL weight collapses the VAE posterior; too little leaves an unsampleable latent space.
- GAN minimax loss has vanishing gradient when D rejects fakes confidently: use the non-saturating loss. Evaluate samples (FID), not losses.
- One-step sampling of a plain flow-matching model collapses to the mean.
- Over-smoothing in deep GNNs; message-passing GNNs are bounded by the 1-WL test.
- Time-invariant linear filters cannot do input-dependent selection.
- Validation data is for decisions, test data for a single report; always report the baseline.

## Chapters

| Chapter | Title | Track |
|---|---|---|
| [9.1](../book/09-architectures/01-convolutional-networks/README.md) | Convolutional neural networks | Core |
| [9.2](../book/09-architectures/02-modern-cnns-and-resnets/README.md) | Modern CNNs and residual networks | Core |
| [9.3](../book/09-architectures/03-rnns-and-lstms/README.md) | RNNs and LSTMs | Core |
| [9.4](../book/09-architectures/04-attention/README.md) | Attention | Core |
| [9.5](../book/09-architectures/05-transformer-from-scratch/README.md) | The Transformer from scratch | Core |
| [9.6](../book/09-architectures/06-embeddings-and-representation-learning/README.md) | Embeddings and representation learning | Core |
| [9.7](../book/09-architectures/07-autoencoders-and-vaes/README.md) | Autoencoders and VAEs | Core |
| [9.8](../book/09-architectures/08-gans/README.md) | Generative adversarial networks | Deep |
| [9.9](../book/09-architectures/09-normalizing-flows/README.md) | Normalizing flows | Deep |
| [9.10](../book/09-architectures/10-diffusion-models/README.md) | Diffusion models | Core |
| [9.11](../book/09-architectures/11-flow-matching/README.md) | Flow matching | Deep |
| [9.12](../book/09-architectures/12-graph-neural-networks/README.md) | Graph neural networks | Deep |
| [9.13](../book/09-architectures/13-state-space-models/README.md) | State-space models and Mamba | Deep |
| [9.14](../book/09-architectures/14-capstone-train-from-scratch/README.md) | Capstone: train a model from scratch | Core |

[Part README](../book/09-architectures/README.md). Core = Fast track; Deep = Full track only.

