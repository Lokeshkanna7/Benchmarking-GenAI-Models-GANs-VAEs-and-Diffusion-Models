# Generative Model Benchmarking — VAE, GAN and Diffusion

A notebook-based study of image generation paradigms, emphasizing MNIST experiments, training dynamics and evaluation. The repository contains executable VAE and diffusion training code plus a GAN visualization notebook that expects external training artifacts.

## A fair comparison

| Question | Evidence to inspect | Main confounder |
|---|---|---|
| Can the VAE reconstruct a digit? | Input and reconstruction pairs | Reconstruction uses an observed input |
| Can diffusion generate a digit? | Samples from the reverse process | Sampling steps affect runtime |
| Is GAN training stable? | Generator and discriminator curves alongside sample grids | A low loss alone cannot rule out mode collapse |

```bash
python -m pip install jupyterlab torch torchvision numpy pandas matplotlib scikit-learn pillow tabulate
jupyter lab
```

## Architecture

```mermaid
flowchart TD
 A[MNIST images] --> B[VAE encoder]
 B --> C[Latent mean and log variance]
 C --> D[Reparameterization]
 D --> E[VAE decoder]
 E --> F[Reconstruction and ELBO]
 A --> G[Forward diffusion]
 G --> H[Time conditioned U-Net]
 H --> I[Noise prediction MSE]
 I --> J[Reverse diffusion sampling]
 K[External GAN logs and images] --> L[GAN visualization notebook]
 F --> M[Experimental plots]
 J --> M
 L --> M
```

| Model | Actual repository implementation |
| --- | --- |
| VAE | Fully connected 784–5000–latent encoder, symmetric decoder, ELBO objective; latent sizes 50 and 500 |
| Diffusion | Simple U-Net, sinusoidal time embeddings, cosine beta schedule, noise MSE, iterative reverse sampling |
| GAN | Reads generator/discriminator loss CSVs, FID logs and generated sample images; training implementation not established here |

## Experiments

The VAE notebook contains runs configured for 100 and 1,000 epochs, batch size 128. The diffusion notebook selects MNIST, 30 epochs and batch size 64, with a Gaussian diffusion class defaulting to 200 timesteps. Configuration values are not proof of completed runs.

The diffusion notebook includes FID and Inception Score evaluation code; the GAN notebook expects external outputs. A fair cross-model benchmark requires consistent data splits, sample counts, image preprocessing and hardware conditions.

## Repository map

- benchmark_MNIST_Variational_Autoencoder.ipynb — VAE training, latent analysis and reconstruction.
- benchmark_genai_diffusion.ipynb — diffusion training, sampling and evaluation.
- benchmark_gan.ipynb — visualization of GAN outputs and metrics.

## Reproduction

Use a Python environment with Jupyter, PyTorch, torchvision, NumPy, matplotlib, pandas, scikit-learn, Pillow and optional torchmetrics image dependencies. Open notebooks individually, inspect configuration and output paths, and run cells in sequence. GPU acceleration is recommended for training. GAN artifacts must be supplied separately.

## Limitations

No common validated benchmark score or completed GAN training pipeline is established by the inspected files. MNIST is a limited image domain; Inception-based metrics require careful interpretation for grayscale digits. Training and metric computation were not rerun during this update.

See [LICENSE](LICENSE).

[Lokesh Kanna Rajaram](https://github.com/Lokeshkanna7) · [LinkedIn](https://www.linkedin.com/in/lokeshkannarajaram/) · [Portfolio](https://lokeshkanna7.github.io/Lokesh-kanna-rajaram/)
