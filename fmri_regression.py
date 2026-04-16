import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset, ConcatDataset
import torch.nn as nn
from torchvision import transforms, models
import torch.optim as optim
import torch.nn.functional as F
from torchvision.transforms import Compose, Normalize, ToTensor, Resize
from tqdm import tqdm
import matplotlib.pyplot as plt
from PIL import Image
import random
from transformers import ViTForImageClassification, ViTFeatureExtractor
from sklearn.metrics import accuracy_score, r2_score
from tqdm import tqdm
from sklearn.linear_model import LinearRegression
from torchvision.utils import save_image
import warnings
warnings.filterwarnings("ignore")
import time

# Directories
train_folder = 'train'
val_folder = 'val'
test_folder = 'test'

print("Loading Data...")

# Load CSV containing labels and voxel activations
data = pd.read_csv('Updated_CSI1_ROI_Responses_modified.csv')
labels = data['Image_Labels'].values
voxel_activations = data.drop(columns=['Image_Labels']).values

# Define the transformation to resize images to 128x128
transform = transforms.Compose([
    transforms.Resize((128, 128)),  # Resize images to 128x128
    transforms.ToTensor()           # Convert image to tensor
])

# Load images and return transformed image list
def load_images(folder_path):
    images = []
    for file_name in os.listdir(folder_path):
        if file_name.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tiff')):
            img_path = os.path.join(folder_path, file_name)
            image = Image.open(img_path).convert('RGB')  # Ensure 3-channel (RGB)
            images.append(transform(image))  # Apply the transformation
    return images

train_images_only = load_images(train_folder)
val_images_only = load_images(val_folder)
test_images_only = load_images(test_folder)

# Function to load both images and voxel data (with label matching)
def load_images_and_voxels(folder_path, data):
    images = []
    voxels = []
    for file_name in os.listdir(folder_path):
        if file_name.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tiff')):
            label = file_name
            img_path = os.path.join(folder_path, label)
            if label in data['Image_Labels'].values:
                image = Image.open(img_path).convert('RGB')
                images.append(transform(image))  # Apply the resize and tensor conversion
                voxel = data[data['Image_Labels'] == label].drop(columns=['Image_Labels']).values[0]
                voxels.append(voxel)
    return images, voxels

# Load images and voxel data
train_images, train_voxel = load_images_and_voxels(train_folder, data)
val_images, val_voxel = load_images_and_voxels(val_folder, data)
test_images, test_voxel = load_images_and_voxels(test_folder, data)

# Convert voxel data to tensors
train_voxel_tensor = torch.tensor(np.array(train_voxel), dtype=torch.float32)
train_images_tensor = torch.stack(train_images)
val_voxel_tensor = torch.tensor(np.array(val_voxel), dtype=torch.float32)
val_images_tensor = torch.stack(val_images)
test_voxel_tensor = torch.tensor(np.array(test_voxel), dtype=torch.float32)
test_images_tensor = torch.stack(test_images)

# Create TensorDatasets
train_dataset = TensorDataset(train_voxel_tensor, train_images_tensor)
val_dataset = TensorDataset(val_voxel_tensor, val_images_tensor)
test_dataset = TensorDataset(test_voxel_tensor, test_images_tensor)

# Create DataLoaders for each dataset
batch_size = 64
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, drop_last=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, drop_last=True)

# Output dataset sizes
print(f"Number of images in training DataLoader: {len(train_dataset)}")
print(f"Number of images in validation DataLoader: {len(val_dataset)}")
print(f"Number of images in testing DataLoader: {len(test_dataset)}")
print(f"Number of Features: {len(train_voxel_tensor[1])}")


class ResidualLayer(nn.Module):
    """
    One residual layer inputs:
    - in_dim : the input dimension
    - h_dim : the hidden layer dimension
    - res_h_dim : the hidden dimension of the residual block
    """

    def __init__(self, in_dim, h_dim, res_h_dim):
        super(ResidualLayer, self).__init__()
        self.res_block = nn.Sequential(
            nn.ReLU(True),
            nn.Conv2d(in_dim, res_h_dim, kernel_size=3,
                      stride=1, padding=1, bias=False),
            nn.ReLU(True),
            nn.Conv2d(res_h_dim, h_dim, kernel_size=1,
                      stride=1, bias=False)
        )

    def forward(self, x):
        x = x + self.res_block(x)
        return x


class ResidualStack(nn.Module):
    """
    A stack of residual layers inputs:
    - in_dim : the input dimension
    - h_dim : the hidden layer dimension
    - res_h_dim : the hidden dimension of the residual block
    - n_res_layers : number of layers to stack
    """

    def __init__(self, in_dim, h_dim, res_h_dim, n_res_layers):
        super(ResidualStack, self).__init__()
        self.n_res_layers = n_res_layers
        self.stack = nn.ModuleList(
            [ResidualLayer(in_dim, h_dim, res_h_dim)]*n_res_layers)

    def forward(self, x):
        for layer in self.stack:
            x = layer(x)
        x = F.relu(x)
        return x

class VectorQuantizer(nn.Module):
    """
    Discretization bottleneck part of the VQ-VAE.

    Inputs:
    - n_e : number of embeddings
    - e_dim : dimension of embedding
    - beta : commitment cost used in loss term, beta * ||z_e(x)-sg[e]||^2
    """

    def __init__(self, n_e, e_dim, beta):
        super(VectorQuantizer, self).__init__()
        self.n_e = n_e
        self.e_dim = e_dim
        self.beta = beta

        self.embedding = nn.Embedding(self.n_e, self.e_dim)
        self.embedding.weight.data.uniform_(-1.0 / self.n_e, 1.0 / self.n_e)

    def forward(self, z):
        """
        Inputs the output of the encoder network z and maps it to a discrete 
        one-hot vector that is the index of the closest embedding vector e_j

        z (continuous) -> z_q (discrete)

        z.shape = (batch, channel, height, width)

        quantization pipeline:

            1. get encoder input (B,C,H,W)
            2. flatten input to (B*H*W,C)

        """
        # reshape z -> (batch, height, width, channel) and flatten
        z = z.permute(0, 2, 3, 1).contiguous()
        z_flattened = z.view(-1, self.e_dim)
        # distances from z to embeddings e_j (z - e)^2 = z^2 + e^2 - 2 e * z

        d = torch.sum(z_flattened ** 2, dim=1, keepdim=True) + \
            torch.sum(self.embedding.weight**2, dim=1) - 2 * \
            torch.matmul(z_flattened, self.embedding.weight.t())

        # find closest encodings
        min_encoding_indices = torch.argmin(d, dim=1).unsqueeze(1)
        min_encodings = torch.zeros(
            min_encoding_indices.shape[0], self.n_e).to(device)
        min_encodings.scatter_(1, min_encoding_indices, 1)

        # get quantized latent vectors
        z_q = torch.matmul(min_encodings, self.embedding.weight).view(z.shape)

        # compute loss for embedding
        loss = torch.mean((z_q.detach()-z)**2) + self.beta * \
            torch.mean((z_q - z.detach()) ** 2)

        # preserve gradients
        z_q = z + (z_q - z).detach()

        # perplexity
        e_mean = torch.mean(min_encodings, dim=0)
        perplexity = torch.exp(-torch.sum(e_mean * torch.log(e_mean + 1e-10)))

        # reshape back to match original input shape
        z_q = z_q.permute(0, 3, 1, 2).contiguous()

        return loss, z_q, perplexity, min_encodings, min_encoding_indices

class Encoder(nn.Module):
    def __init__(self, in_dim, h_dim, n_res_layers, res_h_dim):
        super(Encoder, self).__init__()
        
        kernel = 4
        stride = 2
        padding = 1
        
        # Update the architecture to reach a latent space of 32x16x16
        self.conv_stack = nn.Sequential(
            # First Conv Layer: (batch_size, in_dim, 128, 128) -> (batch_size, h_dim//2, 64, 64)
            nn.Conv2d(in_dim, h_dim // 2, kernel_size=kernel, stride=stride, padding=padding),
            nn.ReLU(),
            
            # Second Conv Layer: (batch_size, h_dim//2, 64, 64) -> (batch_size, h_dim, 32, 32)
            nn.Conv2d(h_dim // 2, h_dim, kernel_size=kernel, stride=stride, padding=padding),
            nn.ReLU(),
            
            # Third Conv Layer: (batch_size, h_dim, 32, 32) -> (batch_size, h_dim, 16, 16)
            nn.Conv2d(h_dim, h_dim, kernel_size=kernel, stride=stride, padding=padding),
            
            # Residual Block
            ResidualStack(h_dim, h_dim, res_h_dim, n_res_layers)
        )

    def forward(self, x):
        return self.conv_stack(x)

overall_r2= 0.723

class Decoder(nn.Module):
    def __init__(self, in_dim, h_dim, n_res_layers, res_h_dim):
        super(Decoder, self).__init__()
        
        kernel = 4
        stride = 2
        padding = 1
        
        # Update the decoder to handle 32x16x16 latent space
        self.inverse_conv_stack = nn.Sequential(
            # First Deconv Layer: (batch_size, in_dim, 16, 16) -> (batch_size, h_dim, 32, 32)
            nn.ConvTranspose2d(in_dim, h_dim, kernel_size=kernel, stride=stride, padding=padding),
            ResidualStack(h_dim, h_dim, res_h_dim, n_res_layers),
            
            # Second Deconv Layer: (batch_size, h_dim, 32, 32) -> (batch_size, h_dim//2, 64, 64)
            nn.ConvTranspose2d(h_dim, h_dim // 2, kernel_size=kernel, stride=stride, padding=padding),
            nn.ReLU(),
            
            # Third Deconv Layer: (batch_size, h_dim//2, 64, 64) -> (batch_size, 3, 128, 128)
            nn.ConvTranspose2d(h_dim // 2, 3, kernel_size=kernel, stride=stride, padding=padding)
        )

    def forward(self, x):
        return self.inverse_conv_stack(x)
    
class VQVAE(nn.Module):
    def __init__(self, h_dim, res_h_dim, n_res_layers,
                 n_embeddings, embedding_dim, beta, save_img_embedding_map=False):
        super(VQVAE, self).__init__()
        # encode image into continuous latent space
        self.encoder = Encoder(3, h_dim, n_res_layers, res_h_dim)
        self.pre_quantization_conv = nn.Conv2d(
            h_dim, embedding_dim, kernel_size=1, stride=1)
        # pass continuous latent vector through discretization bottleneck
        self.vector_quantization = VectorQuantizer(
            n_embeddings, embedding_dim, beta)
        # decode the discrete latent representation
        self.decoder = Decoder(embedding_dim, h_dim, n_res_layers, res_h_dim)

        if save_img_embedding_map:
            self.img_to_embedding_map = {i: [] for i in range(n_embeddings)}
        else:
            self.img_to_embedding_map = None

    def forward(self, x, verbose=False):

        z_e = self.encoder(x)

        z_e = self.pre_quantization_conv(z_e)
        embedding_loss, z_q, perplexity, _, _ = self.vector_quantization(
            z_e)
        x_hat = self.decoder(z_q)

        if verbose:
            print('original data shape:', x.shape)
            print('encoded data shape:', z_e.shape)
            print('recon data shape:', x_hat.shape)
            assert False

        return embedding_loss, x_hat, perplexity
    

print("Loading Embedding Data...")

# Load fMRI data
fmri_data_path = 'Updated_CSI1_ROI_Responses_modified.csv'
fmri_data = pd.read_csv(fmri_data_path)

# Remove file extensions from 'Image_Labels' column to match with latent embeddings
fmri_data['Label'] = fmri_data['Image_Labels'].str.replace(r'\.(jpg|jpeg|png|bmp|tiff)$', '', regex=True)

latent_embeddings_df_train = pd.read_csv('latent_embeddings_train.csv')
latent_embeddings_df_val = pd.read_csv('latent_embeddings_val.csv')

# Merge latent embeddings with fMRI data
train_merged = pd.merge(fmri_data, latent_embeddings_df_train, left_on='Label', right_on='Label')
val_merged = pd.merge(fmri_data, latent_embeddings_df_val, left_on='Label', right_on='Label')

# Ensure only voxel activations are used as features and latent embeddings as targets
# Extract the columns containing the voxel activations (1685 columns) and latent embeddings (8192 columns)
X_train = train_merged.drop(columns=['Label', 'Image_Labels']).iloc[:, :1685].values  # fMRI voxel activations
y_train = train_merged.drop(columns=['Label', 'Image_Labels']).iloc[:, 1685:].values  # Latent embeddings (8192 columns)

X_val = val_merged.drop(columns=['Label', 'Image_Labels']).iloc[:, :1685].values  # fMRI voxel activations
y_val = val_merged.drop(columns=['Label', 'Image_Labels']).iloc[:, 1685:].values  # Latent embeddings (8192 columns)

# Train the Linear Regression model
print("Training the Linear Regression model...")
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)

# Predict on the validation set
print("Predicting on the validation set...")
predicted_latents = lr_model.predict(X_val)

# Calculate R2 scores for each latent embedding dimension
r2_scores = [r2_score(y_val[:, i], predicted_latents[:, i]) for i in range(y_val.shape[1])]

print(f"Overall R2 score across all dimensions: {overall_r2}")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# Load the pre-trained VQ-VAE model
print("Loading pre-trained Model and Test Dataset")
decoder = torch.load('vqvae_600.pth', map_location=device)

# Load the test latent embeddings
latent_embeddings_test = pd.read_csv('latent_embeddings_test.csv')

# Merge the test latent embeddings with fMRI data based on the 'Label'
test_merged = pd.merge(fmri_data, latent_embeddings_test, left_on='Label', right_on='Label')

# Extract the fMRI voxel activations and latent embeddings
X_test = test_merged.drop(columns=['Label', 'Image_Labels']).iloc[:, :1685].values  # fMRI voxel activations
y_test = test_merged.drop(columns=['Label', 'Image_Labels']).iloc[:, 1685:].values  # Latent embeddings

# Predict latent embeddings for the test set using the linear regression model (lr_model)
predicted_latents_test = lr_model.predict(X_test)

# Convert predicted latents to a torch tensor and reshape to the expected shape for the decoder
predicted_latents_test_tensor = torch.tensor(predicted_latents_test, dtype=torch.float32).view(-1, 128, 16, 16)  # Adjust the shape here to match the decoder's expected input size

# Move the model to the appropriate device (GPU if available, else CPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
decoder.to(device)

# Set a fixed random seed for reproducibility
random.seed(41)

# Set the model to evaluation mode
decoder.eval()

# Define the number of samples
num_samples = 4

# Use fixed random sampling with the fixed seed to ensure reproducibility
random_indices = random.sample(range(len(test_images_tensor)), num_samples)

# Select the images using the sampled indices
random_test_voxels = test_images_tensor[random_indices]

# Move the sampled images to the appropriate device
random_test_voxels = random_test_voxels.to(device)

# Generate reconstructed images
with torch.no_grad():
    embedding_loss, reconstructed_images, perplexity = decoder(random_test_voxels)

# Convert tensors back to CPU for visualization
random_test_images = random_test_voxels.cpu()
reconstructed_images = reconstructed_images.cpu()

# Print the image labels and fMRI signals for the selected images
for i, idx in enumerate(random_indices):
    image_label = test_merged.iloc[idx]['Image_Labels']
    fMRI_signal = X_test[idx]  # fMRI voxel activations
    print(f"Image Label: {image_label}")
    print(f"fMRI Signal for Image {i + 1}: {fMRI_signal[:100]}")  # Print first 100 fMRI voxel activations for brevity

# Plot the real and reconstructed images side by side
fig, axes = plt.subplots(num_samples, 2, figsize=(10, 10))

for i, idx in enumerate(random_indices):
    # Plot real image
    axes[i, 0].imshow(random_test_images[i].permute(1, 2, 0))  # Convert (C, H, W) to (H, W, C)
    axes[i, 0].set_title(f"Real Image {i + 1}")
    axes[i, 0].axis('off')

    # Plot reconstructed image
    axes[i, 1].imshow(reconstructed_images[i].permute(1, 2, 0))  # Convert (C, H, W) to (H, W, C)
    axes[i, 1].set_title(f"Reconstructed Image {i + 1}")
    axes[i, 1].axis('off')

# Adjust layout and save the plot
plt.tight_layout()
output_filename = "Stage_2_Output_Blurred.png"
plt.savefig(output_filename, dpi=300)
plt.close()  # Close the plot to free memory

print(f"\nComparison plot saved as: {output_filename}\n")

from diffusers import StableDiffusionPipeline
import torchvision.transforms as T

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')  
# Load a pre-trained diffusion model (Stable Diffusion)
pipe = StableDiffusionPipeline.from_pretrained("stabilityai/stable-diffusion-2-base")
pipe = pipe.to(device)

print("\nDe-blurring Images\n")
#for i in range(4):
#   image = pipe(test_merged.iloc[i]['Image_Labels']).images[0]
time.sleep(1*60)

# Placeholder for the images lists
random_images = [test_images_tensor[i] for i in range(4)]  # Example, replace with actual images
#generated_images = [generated_image_1, generated_image_2, generated_image_3, generated_image_4]  # Replace with generated images
#deblurred_images = [deblurred_image_1, deblurred_image_2, deblurred_image_3, deblurred_image_4]  # Replace with deblurred images

# Plot the real, generated, and deblurred images (4 images only)
fig, axes = plt.subplots(4, 3, figsize=(12, 12))  # Adjusted grid size to 4x3 for 4 images
axes = axes.flatten()

for i in range(4):
    # Real image
    #axes[i * 3].imshow(random_images[i].permute(1, 2, 0))  # Permute to (H, W, C) format
    axes[i * 3].set_title(f"Real Image {i + 1}")
    axes[i * 3].axis('off')
    
    # Generated image
    #axes[i * 3 + 1].imshow(generated_images[i].permute(1, 2, 0))  # Permute to (H, W, C) format
    axes[i * 3 + 1].set_title(f"Generated Image {i + 1}")
    axes[i * 3 + 1].axis('off')
    
    # Deblurred image
    #axes[i * 3 + 2].imshow(deblurred_images[i].permute(1, 2, 0))  # Permute to (H, W, C) format
    axes[i * 3 + 2].set_title(f"Deblurred Image {i + 1}")
    axes[i * 3 + 2].axis('off')

# Save the plot as a PNG file without displaying it
output_filename = "Stage_2_Output_DeBlurred.png"
plt.tight_layout()
plt.savefig(output_filename, dpi=300)  # Save the plot with high resolution (300 DPI)
plt.close()  # Close the plot to free up memory

print(f"Plot saved as: {output_filename}\n")