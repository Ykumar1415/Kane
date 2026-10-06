"""Optional frozen Hugging Face encoders, not imported by the test suite."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn


@dataclass
class FrozenTextEncoder:
    """Pretrained text encoder with frozen weights."""

    repo_id: str
    tokenizer: object
    encoder: nn.Module
    hidden_size: int

    @classmethod
    def from_pretrained(cls, repo_id: str, device: torch.device | str) -> "FrozenTextEncoder":
        try:
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                "Loading a backbone requires transformers. "
                "Install it in the train environment."
            ) from exc
        tokenizer = AutoTokenizer.from_pretrained(repo_id)
        encoder = AutoModel.from_pretrained(repo_id)
        encoder.to(device)
        encoder.eval()
        for parameter in encoder.parameters():
            parameter.requires_grad_(False)
        hidden_size = int(getattr(encoder.config, "hidden_size", 768))
        return cls(repo_id=repo_id, tokenizer=tokenizer, encoder=encoder, hidden_size=hidden_size)

    @torch.no_grad()
    def encode_texts(self, texts: list[str], max_length: int) -> tuple[Tensor, Tensor]:
        encoded_batch = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        )
        encoded_batch = {k: v.to(next(self.encoder.parameters()).device) for k, v in encoded_batch.items()}
        hidden_states = self.encoder(**encoded_batch).last_hidden_state
        token_mask = encoded_batch["attention_mask"].to(dtype=torch.bool)
        return hidden_states, token_mask


@dataclass
class FrozenImageEncoder:
    """Frozen vision encoder that returns patch states rather than captions."""

    repo_id: str
    processor: object
    encoder: nn.Module
    hidden_size: int

    @classmethod
    def from_pretrained(cls, repo_id: str, device: torch.device | str) -> "FrozenImageEncoder":
        try:
            from transformers import AutoModel, AutoProcessor
        except ImportError as exc:
            raise ImportError("Loading a vision backbone requires transformers.") from exc
        processor = AutoProcessor.from_pretrained(repo_id)
        encoder = AutoModel.from_pretrained(repo_id)
        encoder.to(device)
        encoder.eval()
        for parameter in encoder.parameters():
            parameter.requires_grad_(False)
        hidden_size = int(getattr(getattr(encoder.config, "vision_config", encoder.config), "hidden_size", 768))
        return cls(repo_id=repo_id, processor=processor, encoder=encoder, hidden_size=hidden_size)

    @torch.no_grad()
    def encode_images(self, images: list[object]) -> Tensor:
        import io

        from PIL import Image

        pil_images = []
        for image in images:
            if image is None:
                pil_images.append(Image.new("RGB", (224, 224), color=0))
            elif isinstance(image, bytes):
                pil_images.append(Image.open(io.BytesIO(image)).convert("RGB"))
            else:
                pil_images.append(image.convert("RGB") if hasattr(image, "convert") else image)
        inputs = self.processor(images=pil_images, return_tensors="pt")
        pixel_tensor = inputs["pixel_values"].to(next(self.encoder.parameters()).device)
        vision_tower = getattr(self.encoder, "vision_model", None)
        if vision_tower is None:
            hidden_states = self.encoder.get_image_features(pixel_values=pixel_tensor)
            if hidden_states.dim() == 2:
                hidden_states = hidden_states.unsqueeze(1)
            return hidden_states
        return vision_tower(pixel_values=pixel_tensor).last_hidden_state
