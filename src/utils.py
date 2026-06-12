import os
import torch
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger('fake_detection')

def ensure_dir(path: str):
    Path(path).mkdir(parents=True, exist_ok=True)

def save_model(model, path: str):
    ensure_dir(os.path.dirname(path))
    torch.save(model.state_dict(), path)
    logger.info(f"Saved model to {path}")

def load_state_dict_to_model(model, path: str, map_location=None):
    model.load_state_dict(torch.load(path, map_location=map_location))
    logger.info(f"Loaded model state from {path}")
    return model
