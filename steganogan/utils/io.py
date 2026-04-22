from __future__ import annotations

from pathlib import Path

from PIL import Image
from torchvision import transforms
from torchvision.transforms.functional import to_pil_image


def load_image_as_tensor(image_path: str | Path, image_size: int | None = None):
    image_path = Path(image_path)
    with Image.open(image_path) as image:
        image = image.convert("RGB")
        if image_size is not None:
            image = image.resize((image_size, image_size), Image.Resampling.BICUBIC)
        tensor = transforms.ToTensor()(image).unsqueeze(0)
    return tensor


def save_tensor_image(image_tensor, output_path: str | Path) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tensor = image_tensor.detach().cpu().clamp(0.0, 1.0)
    if tensor.dim() == 4:
        tensor = tensor[0]
    to_pil_image(tensor).save(output_path)
    return output_path

