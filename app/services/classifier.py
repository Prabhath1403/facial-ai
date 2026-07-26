import torch
import torchvision.models as models
import torchvision.transforms as transforms
import torch.nn as nn
from PIL import Image
import io
import logging
from typing import Tuple

logger = logging.getLogger(__name__)

class SkinClassifier:
    def __init__(self, model_path: str, class_names: list[str]):
        self.class_names = class_names
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Loading SkinClassifier to run on device: {self.device}")
        
        try:
            # 1. Initialize the EfficientNetV2-M architecture
            self.model = models.efficientnet_v2_m(weights=None)
            
            # 2. Modify the classification head (classifier[1] is the linear output layer)
            in_features = self.model.classifier[1].in_features
            self.model.classifier[1] = nn.Linear(in_features, len(class_names))
            
            # 3. Load state dict
            logger.info(f"Loading model weights from: {model_path}")
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            self.model.to(self.device)
            self.model.eval()

            # Optimize CPU threads to prevent core thrashing
            if self.device.type == "cpu":
                torch.set_num_threads(4)
                logger.info("PyTorch CPU threads restricted to 4 for optimized serving.")

            logger.info("Model weights loaded successfully.")
        except Exception as e:
            logger.error(f"Failed to load PyTorch weights: {e}")
            raise e

        # 4. Standard preprocessing pipeline for EfficientNetV2-M (adjust sizes as needed)
        self.transform = transforms.Compose([
            transforms.Resize(384),
            transforms.CenterCrop(384),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406], 
                std=[0.229, 0.224, 0.225]
            )
        ])

    def predict(self, image_bytes: bytes) -> Tuple[str, float]:
        try:
            image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            tensor = self.transform(image).unsqueeze(0).to(self.device)
            
            with torch.inference_mode():
                outputs = self.model(tensor)
                probabilities = torch.nn.functional.softmax(outputs, dim=1)[0]
                confidence, index = torch.max(probabilities, dim=0)
                
            predicted_class = self.class_names[index.item()]
            return predicted_class, confidence.item()
        except Exception as e:
            logger.error(f"Inference prediction failed: {e}")
            raise e
