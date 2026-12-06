"""Everything the app needs: load the saved model, preprocess a photo, classify, explain."""
import numpy as np
import timm
import torch
from PIL import ImageOps
from torchvision.transforms import v2

from src.data import IMG_SIZE, eval_transform
from src.gradcam import grad_cam, overlay


def load_bundle(path="models/recycling_sorter.pt"):
    """Rebuild the network from the saved bundle. No internet needed: weights come from the file."""
    bundle = torch.load(path, map_location="cpu", weights_only=False)
    model = timm.create_model(bundle["arch"], pretrained=False, num_classes=len(bundle["classes"]))
    state = {k: v.float() for k, v in bundle["state_dict"].items()}  # saved as float16 to halve the size
    model.load_state_dict(state)
    model.eval()
    return model, bundle


def prepare(image):
    """PIL image of any size or mode -> RGB, upright, as the model saw training photos."""
    image = ImageOps.exif_transpose(image)
    return image.convert("RGB")


@torch.no_grad()
def classify(model, image, classes):
    """Return {class: probability}, most likely first."""
    x = eval_transform()(prepare(image)).unsqueeze(0)
    probs = torch.softmax(model(x), dim=1)[0]
    order = torch.argsort(probs, descending=True)
    return {classes[i]: float(probs[i]) for i in order}


def explain(model, image):
    """Grad-CAM overlay (224 x 224 RGB floats 0 to 1) for the predicted class."""
    image = prepare(image)
    x = eval_transform()(image).unsqueeze(0)
    last_conv = model.get_submodule(model.feature_info[-1]["module"])  # blocks.6 in EfficientNet-B0, layer4 in a ResNet
    cam = grad_cam(model, x, last_conv)
    shown = v2.Compose([v2.Resize(IMG_SIZE), v2.CenterCrop(IMG_SIZE)])(image)  # the exact square the model saw
    return overlay(np.array(shown), cam)
