import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np
import os
import warnings

# To avoid potential issues
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
warnings.filterwarnings("ignore", category=DeprecationWarning)

# select device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Define Generator and Discriminator 
class Generator (nn.Module):
    def __init__(self, latent_dim=10):
        super(Generator, self).__init__()
        self.lantent_dim = latent_dim
        self.model = nn.Sequential(
            nn.Linear(self.lantent_dim, 128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 512),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 1024),
            nn.BatchNorm1d(1024),
            nn.LeakyReLU(0.2),
            nn.Linear(1024, 784),
            nn.Tanh()
        )
    def forward(self, x):
        img = self.model(x)
        img = img.view(img.size(0), 1, 28, 28)
        return img
class Discriminator (nn.Module):
    def __init__(self):
        super(Discriminator, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(784, 512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )
    def forward(self, x):
        img_flat = x.view(x.size(0), -1)
        validity = self.model(img_flat)
        return validity

# set parameters and create objects
latent_dim = 100
generator = Generator(latent_dim).to(device)
discriminator = Discriminator().to(device)
adversarial_loss = nn.BCELoss()
optimizer_G = torch.optim.Adam(generator.parameters(), lr=0.0002, betas=(0.5, 0.999)) 
optimizer_D = torch.optim.Adam(discriminator.parameters(), lr=0.0002, betas=(0.5, 0.999))

# prepare data
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])
dataloader = torch.utils.data.DataLoader(torchvision.datasets.MNIST('./data/mnist', train=True, download=True, transform=transform), batch_size=128, shuffle=True)

# to save images
def save_generated_images(epoch,gen_imgs, nrow=8, view_per=10):
    gen_imgs = 0.5 * gen_imgs + 0.5
    fix, axs = plt.subplots(1, 1, figsize=(8, 8))
    axs.axis('off')
    axs.imshow(np.transpose(torchvision.utils.make_grid(gen_imgs[:64], nrow=nrow, padding = 2, normalize=True).cpu(), (1, 2, 0)))
    plt.savefig(f"gan_generated_epoch_{epoch+view_per}.png")
    plt.close()

# training function
def train_gan(epochs, view_per=10):
    for epoch in range(epochs):
        for i, (imgs, _) in enumerate(dataloader):
            batch_size = imgs.shape[0]
            real = torch.ones(batch_size, 1).to(device)
            fake = torch.zeros(batch_size, 1).to(device)

            real_imgs = imgs.to(device)

            optimizer_G.zero_grad()
            z = torch.randn(batch_size, latent_dim).to(device)
            gen_imgs = generator(z)

            g_loss = adversarial_loss(discriminator(gen_imgs), real)
            g_loss.backward()
            optimizer_G.step()

            optimizer_D.zero_grad()
            real_loss = adversarial_loss(discriminator(real_imgs), real)
            fake_loss = adversarial_loss(discriminator(gen_imgs.detach()), fake)
            d_loss = (real_loss + fake_loss) / 2
            d_loss.backward()
            optimizer_D.step()
        if epoch % view_per == 0:
            print(f"[Epoch {epoch+view_per}/{epochs}] [D loss: {d_loss.item()}] [G loss: {g_loss.item()}]")
            save_generated_images(epoch, gen_imgs)

# define generate new images function
def generate_new_images(num_images=16):
    generator.eval()
    with torch.no_grad():
        z = torch.randn(num_images, latent_dim).to(device)
        gen_imgs = generator(z)
        gen_imgs = 0.5 * gen_imgs + 0.5
        fix, axs = plt.subplots(4, 4, figsize=(8, 8))
        for i,ax in enumerate(axs.flat):
            ax.imshow(gen_imgs[i].cpu().squeeze(), cmap='gray')
            ax.axis('off')
        plt.tight_layout()
        plt.show()

# start training
train_gan(epochs=200, view_per=10)
generate_new_images(num_images=16)

        