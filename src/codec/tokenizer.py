from __future__ import annotations

from typing import List, Sequence


class ByteTokenizer:
    """UTF-8 byte-level CTC vocabulary (0 = blank, 1..256 = byte + 1)."""

    blank_id: int = 0
    vocab_size: int = 257

    def encode(self, text: str) -> List[int]:
        if not text:
            return []
        return [b + 1 for b in text.encode("utf-8")]

    def decode_bytes(self, ids: Sequence[int]) -> str:
        raw = bytes(int(i) - 1 for i in ids if 1 <= int(i) <= 256)
        return raw.decode("utf-8", errors="ignore")

    def decode_ctc_greedy(self, ids: Sequence[int]) -> str:
        collapsed: List[int] = []
        prev: int | None = None
        for idx in ids:
            idx_int = int(idx)
            if idx_int != prev:
                if idx_int != self.blank_id:
                    collapsed.append(idx_int)
                prev = idx_int
        return self.decode_bytes(collapsed)

    @staticmethod
    def _levenshtein(a: str, b: str) -> int:
        if len(a) < len(b):
            a, b = b, a
        if not b:
            return len(a)
        prev = list(range(len(b) + 1))
        for i, ca in enumerate(a, start=1):
            curr = [i]
            for j, cb in enumerate(b, start=1):
                cost = 0 if ca == cb else 1
                curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
            prev = curr
        return prev[-1]

    @classmethod
    def compute_cer(cls, pred: str, ref: str) -> float:
        if not ref:
            return 0.0 if not pred else 1.0
        return cls._levenshtein(pred, ref) / len(ref)
