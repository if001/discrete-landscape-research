"""Count logical decoder training matrix FLOPs for fixed-length inputs."""

from dataclasses import dataclass


@dataclass(frozen=True)
class DecoderCompute:
    layers: int
    width: int
    ff_width: int
    vocab: int

    @classmethod
    def from_specification(cls, specification):
        return cls(*(specification[name] for name in ("layers", "width", "ff_width", "vocab")))

    def flops_per_input_token(self, length):
        matrices = self.layers * (4 * self.width**2 + 2 * self.width * self.ff_width)
        matrices += self.width * self.vocab
        return 6 * matrices + 6 * self.layers * self.width * (length + 1)

    def snapshot(self, sequences, length):
        tokens = sequences * length
        return {"input_sequences": sequences, "input_tokens": tokens, "sequence_length": length,
                "core_flops": tokens * self.flops_per_input_token(length),
                "convention": "decoder-linear-and-causal-attention-fwd-bwd-v1"}
