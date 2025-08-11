This project aims to provide hands-on experience with three major classes of generative models — Generative Adversarial Networks (GANs), Variational Autoencoders (VAEs), and Diffusion Models. Students will implement simplified versions of each model, train them on image datasets (e.g., MNIST, CIFAR-10, CelebA), and compare their generated samples, training dynamics, and evaluation metrics.

The goal is not to beat SOTA but to understand the mechanisms behind each approach, gain intuition for their strengths and limitations, and benchmark their performance in a consistent setting.

Goals

Implement foundational versions of VAE, GAN, and Denoising Diffusion Probabilistic Models (DDPM).

Compare their ability to model image data from simple to moderately complex datasets.

Study training behaviors: convergence, stability, sample quality.

Evaluate outputs using perceptual and statistical metrics.

Models to Implement

VAE (Kingma & Welling)

Encoder + decoder architecture

Latent sampling with reparameterization

Gaussian likelihood and KL-divergence loss

GAN (Goodfellow et al.)

Simple DCGAN architecture

Generator vs Discriminator adversarial training

Use non-saturating loss for stability

DDPM (Ho et al., 2020)

Forward noising process (q)

Reverse denoising process (pθ)

Start with basic U-Net-based denoising model

Use fixed variance schedule for simplicity

Datasets

MNIST

Handwritten digits, grayscale 28×28

Good for fast experimentation

CIFAR-10

10 object classes, RGB 32×32

More colorful, diverse scenes

CelebA (Optional/Advanced)

Human face images, 64×64 or 128×128

For testing on structured data

Technologies

Framework: PyTorch (strongly preferred for modularity)

Architectures:

VAE: MLP or CNN-based encoder/decoder

GAN: DCGAN-style generator/discriminator

DDPM: Simple U-Net with cosine or linear noise schedule

Tools:

matplotlib, seaborn for visualizations

torchvision.utils.make_grid() for grid image outputs

Evaluation Metrics

Inception Score (IS): For diversity and realism (on CIFAR-10)

Fréchet Inception Distance (FID): Distance between generated and real distribution

ELBO (for VAE): Evidence Lower Bound

Sample Diversity: Number of unique samples generated

Qualitative Analysis: Visual side-by-side comparisons

Deliverables

Three implemented models in vae.py, gan.py, and diffusion.py

Dataset-specific training scripts: train_mnist.py, train_cifar.py, etc.

Output folders:

Checkpoints

Sample images from each model

Evaluation plots (loss curves, FID score over epochs)

A comparison notebook (benchmark.ipynb) with:

Training logs

Generated image grids

Evaluation summary table

README with:

Environment setup

Instructions for training and benchmarking

Notes on hyperparameters and model differences

Learning Outcomes

Gain working knowledge of three generative modeling paradigms.

Understand the differences between latent variable models (VAEs), adversarial training (GANs), and iterative refinement (Diffusion Models).

Develop practical skills in evaluating image generation quality.

Learn how to design and run experiments fairly across models and datasets.
