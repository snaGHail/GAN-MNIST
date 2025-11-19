# GAN & MNIST

(It is homework of AI Course in school)

This project implements a Generative Adversarial Network (GAN) to generate handwritten digits similar to those in the MNIST dataset. The GAN consists of a generator and a discriminator, trained in an adversarial manner.

## Features
- **Generator**: Creates 28x28 grayscale images of digits from random noise.
- **Discriminator**: Distinguishes between real MNIST images and generated images.
- **Training**: Adversarial training using Binary Cross-Entropy Loss.
- **Dataset**: MNIST dataset, automatically downloaded if not present.

## How to Run
1. Ensure you have Python and the required libraries installed.
2. Install dependencies:
   ```bash
   pip install torch torchvision matplotlib numpy
   ```
3. Run the training script:
   ```bash
   python main.py
   ```

## Output
- The script saves generated images every 10 epochs as `gan_generated_epoch_<epoch>.png`.
- Training progress is logged in the terminal, showing the generator and discriminator losses.

## Notes
- The training process uses the GPU if available; otherwise, it falls back to the CPU.
- Adjust the number of epochs or batch size in the `train_gan` function if needed.
