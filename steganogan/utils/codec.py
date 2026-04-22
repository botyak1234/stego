from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence
import torch

@dataclass
class TextBitCodec:
    max_message_bytes: int = 32
    length_prefix_bits: int = 16
    encoding: str = "utf-8"

    @property
    def payload_bits(self) -> int:
        return self.max_message_bytes * 8

    @property
    def total_bits(self) -> int:
        return self.length_prefix_bits + self.payload_bits

    def to_config(self) -> dict:
        return {
            "max_message_bytes": self.max_message_bytes,
            "length_prefix_bits": self.length_prefix_bits,
            "encoding": self.encoding,
        }

    @classmethod
    def from_config(cls, config: dict) -> "TextBitCodec":
        return cls(
            max_message_bytes=config["max_message_bytes"],
            length_prefix_bits=config["length_prefix_bits"],
            encoding=config.get("encoding", "utf-8"),
        )

    def _int_to_bits(self, value: int, width: int) -> list[int]:
        return [(value >> shift) & 1 for shift in reversed(range(width))]

    def _bits_to_int(self, bits: Sequence[int]) -> int:
        value = 0
        for bit in bits:
            value = (value << 1) | int(bit)
        return value

    def text_to_bits(self, text: str) -> list[int]:
        payload = text.encode(self.encoding, errors="ignore")[: self.max_message_bytes]
        payload_length = len(payload)

        prefix_bits = self._int_to_bits(payload_length, self.length_prefix_bits)
        payload_bits: list[int] = []
        for byte in payload:
            payload_bits.extend(self._int_to_bits(byte, 8))

        padding = [0] * (self.payload_bits - len(payload_bits))
        return prefix_bits + payload_bits + padding

    def text_to_tensor(self, text: str):


        return torch.tensor(self.text_to_bits(text), dtype=torch.float32)

    def batch_texts_to_tensor(self, texts: Iterable[str]):


        return torch.stack([self.text_to_tensor(text) for text in texts], dim=0)

    def _coerce_bits(self, bits) -> list[int]:
        if hasattr(bits, "detach"):
            bits = bits.detach().cpu().flatten().tolist()
        values = [float(bit) for bit in bits]
        threshold = 0.0 if any(value < 0.0 or value > 1.0 for value in values) else 0.5
        return [1 if value >= threshold else 0 for value in values]

    def bits_to_text(self, bits) -> str:
        flat_bits = self._coerce_bits(bits)
        prefix = flat_bits[: self.length_prefix_bits]
        payload_length = min(
            self.max_message_bytes,
            self._bits_to_int(prefix),
        )
        payload_bits = flat_bits[self.length_prefix_bits : self.length_prefix_bits + payload_length * 8]

        byte_values = []
        for offset in range(0, len(payload_bits), 8):
            chunk = payload_bits[offset : offset + 8]
            if len(chunk) < 8:
                break
            byte_values.append(self._bits_to_int(chunk))
        return bytes(byte_values).decode(self.encoding, errors="ignore")
