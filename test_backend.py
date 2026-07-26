import sys
import logging
from app.core.config import settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("TestBackend")

def test_imports():
    logger.info("Testing imports...")
    try:
        import torch
        import torchvision
        import fastapi
        import groq
        import sqlalchemy
        logger.info("  All core packages (torch, torchvision, fastapi, groq, sqlalchemy) imported successfully!")
    except ImportError as e:
        logger.error(f"  Import failed: {e}")
        logger.info("  Please run: pip install -r requirements.txt")
        return False
    return True

def test_config():
    logger.info("Testing configuration...")
    logger.info(f"  Model Path: {settings.MODEL_PATH}")
    logger.info(f"  Database URL: {settings.DATABASE_URL}")
    logger.info(f"  Classes configured ({len(settings.CLASS_NAMES)}):")
    for idx, c in enumerate(settings.CLASS_NAMES):
        logger.info(f"    Index {idx}: {c}")
    return True

def test_model_loading():
    logger.info("Testing PyTorch model load...")
    try:
        from app.services.classifier import SkinClassifier
        # Instantiate classifier
        classifier = SkinClassifier(
            model_path=settings.MODEL_PATH,
            class_names=settings.CLASS_NAMES
        )
        logger.info("  Classifier loaded onto memory and initialized successfully!")
        logger.info(f"  Inference Device: {classifier.device}")
    except Exception as e:
        logger.error(f"  Failed to load the model: {e}")
        logger.error("  Make sure your 'best_model.pth' matches the EfficientNetV2-M architecture.")
        return False
    return True

if __name__ == "__main__":
    logger.info("=== AuraDerm Backend Diagnostic Test ===")
    
    imports_ok = test_imports()
    config_ok = test_config()
    
    if imports_ok:
        model_ok = test_model_loading()
    else:
        logger.warning("Skipping model load test due to missing packages.")
        model_ok = False
        
    print("\n=== Summary ===")
    print(f"Imports Status: {'PASS' if imports_ok else 'FAIL'}")
    print(f"Config Status:  {'PASS' if config_ok else 'FAIL'}")
    print(f"Model Status:   {'PASS' if model_ok else 'FAIL'}")
    
    if not (imports_ok and config_ok and model_ok):
        sys.exit(1)
    else:
        sys.exit(0)
