import torch
from .pcnn import PatchCNN
from .head import ArcFace

def build_model(args):
    """
    Factory function to build and initialize PatchCNN backbone model.
    """
    model = PatchCNN(input_size=args.input_size, patch_size=args.patch_size)
    if hasattr(args, 'gpu') and args.gpu is not None and torch.cuda.is_available():
        model = model.to(f"cuda:{args.gpu}")
    return model