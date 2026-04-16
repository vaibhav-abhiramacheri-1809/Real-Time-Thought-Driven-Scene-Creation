import os
import torch
from transformers import ViTImageProcessor, ViTForImageClassification
from PIL import Image

# Load the pre-trained Vision Transformer (ViT) model and image processor
model = ViTForImageClassification.from_pretrained('google/vit-base-patch16-224')
processor = ViTImageProcessor.from_pretrained('google/vit-base-patch16-224')

def preprocess_image(img_path):
    # Load image and apply ViT-specific preprocessing
    img = Image.open(img_path).convert("RGB")
    inputs = processor(images=img, return_tensors="pt")  # Return PyTorch tensors
    return inputs['pixel_values']

def classify_and_save_images(original_directory, new_directory):
    for filename in os.listdir(original_directory):
        if filename.startswith('COCO_train2014') or filename.endswith('.JPEG'):
            img_path = os.path.join(original_directory, filename)

            # Preprocess the image
            img_tensor = preprocess_image(img_path)

            # Predict the label
            with torch.no_grad():  # Disable gradient calculation
                outputs = model(img_tensor)
                logits = outputs.logits
                predicted_class_idx = logits.argmax(-1).item()
                label = model.config.id2label[predicted_class_idx]

            # Create the new file name with the original extension
            new_filename = f"{label}_{filename}"
            new_filepath = os.path.join(new_directory, new_filename)

            # Save the image with the new name in the new directory
            img = Image.open(img_path)
            img.save(new_filepath)

            print(f"Image: {filename} -> New Label: {label}, Saved as: {new_filename}")

# Define the directories
original_directory = 'Images/'  # Replace with the actual path to your images

# Define the updated directory (one level above the original directory)
parent_directory = os.path.dirname(original_directory)
new_directory = os.path.join(parent_directory, 'updated')

# Create the new directory if it doesn't exist
if not os.path.exists(new_directory):
    os.makedirs(new_directory)

# Run the classification and saving process
classify_and_save_images(original_directory, new_directory)
