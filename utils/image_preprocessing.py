"""
Shared image preprocessing pipeline.

This must EXACTLY match the transforms used during model training.
Keeping it in one place prevents a mismatch between training-time
and inference-time preprocessing — a common, hard-to-spot bug.
"""

import torchvision.transforms as transforms
from PIL import Image
import io

# Training-time transform parameters
INPUT_SIZE = 224
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

inference_transform = transforms.Compose([
    transforms.Resize(INPUT_SIZE),
    transforms.CenterCrop(INPUT_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=MEAN, std=STD),
])


def preprocess_image(image_bytes: bytes):
    """
    Convert raw image bytes into a model-ready tensor.

    Returns:
        torch.Tensor of shape (1, 3, INPUT_SIZE, INPUT_SIZE)
    """
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    return inference_transform(image).unsqueeze(0)
