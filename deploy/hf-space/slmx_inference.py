"""Inference for lil-Shakespeare's SLVE checkpoints."""

import codecs
import math
import struct
import sys

import torch
from torch import nn
from torch.nn import functional as F


WIDTH = 336
BLOCKS = 8
HEADS = 6
HEAD_WIDTH = WIDTH // HEADS
HIDDEN = 8 * WIDTH // 3
BASE_VOCAB = 256
MAX_VOCAB = 512
MAX_TOKEN_BYTES = 256
SLVE_FEATURES = 31
EPSILON = 1e-5


class ByteBPE:
    def __init__(self, merges):
        pieces = [bytes([byte]) for byte in range(BASE_VOCAB)]
        seen = set()
        for left, right in merges:
            if not (0 <= left < len(pieces) and 0 <= right < len(pieces)):
                raise ValueError("Invalid token ID in the checkpoint BPE merges.")
            if (left, right) in seen:
                raise ValueError("Duplicate BPE merge in the checkpoint.")
            piece = pieces[left] + pieces[right]
            if len(piece) > MAX_TOKEN_BYTES:
                raise ValueError("A checkpoint BPE token exceeds the size limit.")
            seen.add((left, right))
            pieces.append(piece)
        self.merges = tuple(merges)
        self.pieces = tuple(pieces)

    def encode(self, text):
        ids = list(text.encode("utf-8"))
        for merged_id, (left, right) in enumerate(self.merges, BASE_VOCAB):
            if len(ids) < 2:
                break
            merged = []
            i = 0
            while i < len(ids):
                if ids[i] == left and i + 1 < len(ids) and ids[i + 1] == right:
                    merged.append(merged_id)
                    i += 2
                else:
                    merged.append(ids[i])
                    i += 1
            ids = merged
        return ids

    def decode(self, ids):
        return b"".join(self.pieces[i] for i in ids).decode("utf-8", errors="replace")


def apply_rope(tensor, cos, sin):
    even = tensor[..., 0::2]
    odd = tensor[..., 1::2]
    return torch.stack((cos * even - sin * odd, sin * even + cos * odd), dim=-1).flatten(-2)


class TransformerBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.query = nn.Linear(WIDTH, WIDTH)
        self.key = nn.Linear(WIDTH, WIDTH)
        self.value = nn.Linear(WIDTH, WIDTH)
        self.attention_out = nn.Linear(WIDTH, WIDTH)
        self.attention_norm = nn.LayerNorm(WIDTH, eps=EPSILON)
        self.ff_in = nn.Linear(WIDTH, 2 * HIDDEN)
        self.ff_out = nn.Linear(HIDDEN, WIDTH)
        self.ff_norm = nn.LayerNorm(WIDTH, eps=EPSILON)

    def forward(self, sequence, cos, sin):
        batch, length, _ = sequence.shape
        normalized = self.attention_norm(sequence)
        head_shape = (batch, length, HEADS, HEAD_WIDTH)
        query = self.query(normalized).reshape(head_shape).transpose(1, 2)
        key = self.key(normalized).reshape(head_shape).transpose(1, 2)
        value = self.value(normalized).reshape(head_shape).transpose(1, 2)
        attention = F.scaled_dot_product_attention(
            apply_rope(query, cos, sin), apply_rope(key, cos, sin), value, is_causal=True
        )
        sequence = sequence + self.attention_out(attention.transpose(1, 2).reshape(batch, length, WIDTH))
        gate, up = self.ff_in(self.ff_norm(sequence)).chunk(2, dim=-1)
        return sequence + self.ff_out(F.silu(gate) * up)


class LilShakespeare(nn.Module):
    def __init__(self, context, tokenizer):
        super().__init__()
        self.context = context
        self.tokenizer = tokenizer
        vocab_size = len(tokenizer.pieces)
        self.embedding = nn.Embedding(vocab_size, WIDTH)
        self.output_bias = nn.Parameter(torch.zeros(vocab_size))
        self.blocks = nn.ModuleList(TransformerBlock() for _ in range(BLOCKS))
        self.final_norm = nn.LayerNorm(WIDTH, eps=EPSILON)
        positions = torch.arange(context, dtype=torch.float32)
        frequencies = 10000.0 ** (-torch.arange(0, HEAD_WIDTH, 2, dtype=torch.float32) / HEAD_WIDTH)
        angles = positions[:, None] * frequencies
        self.register_buffer("rope_cos", angles.cos(), persistent=False)
        self.register_buffer("rope_sin", angles.sin(), persistent=False)

    def forward(self, token_ids):
        length = token_ids.shape[1]
        if not 1 <= length <= self.context:
            raise ValueError("Sequence length must fit the model context.")
        sequence = self.embedding(token_ids)
        cos, sin = self.rope_cos[:length], self.rope_sin[:length]
        for block in self.blocks:
            sequence = block(sequence, cos, sin)
        return F.linear(self.final_norm(sequence), self.embedding.weight, self.output_bias)

    def generate(self, prompt, max_new_tokens=96, temperature=0.8, top_k=20):
        continuation = ""
        for continuation in self.stream_generate(prompt, max_new_tokens, temperature, top_k):
            pass
        return continuation

    @torch.inference_mode()
    def stream_generate(self, prompt, max_new_tokens=96, temperature=0.8, top_k=20):
        if not math.isfinite(temperature) or temperature <= 0 or top_k < 0:
            raise ValueError("Expected a positive finite temperature and nonnegative top-k.")
        if max_new_tokens < 0:
            raise ValueError("Expected a nonnegative generation length.")

        # Match the native generator: space padding at the left, then a sliding window.
        ids = self.tokenizer.encode(prompt)[-self.context:]
        padded = [ord(" ")] * (self.context - len(ids)) + ids
        window = torch.tensor([padded], dtype=torch.long, device=self.output_bias.device)
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        continuation = ""
        generated = []
        for _ in range(max_new_tokens):
            logits = self(window)[0, -1].float()
            if top_k == 1:
                next_id = logits.argmax().view(1)
            elif 0 < top_k < logits.numel():
                sorted_ids = torch.argsort(logits, descending=True, stable=True)[:top_k]
                scores = logits[sorted_ids]
                next_id = sorted_ids[torch.multinomial(((scores - scores.max()) / temperature).softmax(0), 1)]
            else:
                next_id = torch.multinomial(((logits - logits.max()) / temperature).softmax(0), 1)
            generated.append(next_id)
            window = torch.cat((window[:, 1:], next_id.view(1, 1)), dim=1)

            # Batch GPU-to-CPU copies and Gradio updates every four tokens.
            if len(generated) == 4:
                token_ids = torch.cat(generated).tolist()
                generated.clear()
                chunk = decoder.decode(b"".join(self.tokenizer.pieces[i] for i in token_ids))
                if chunk:
                    continuation += chunk
                    yield continuation

        remaining_ids = torch.cat(generated).tolist() if generated else []
        chunk = decoder.decode(b"".join(self.tokenizer.pieces[i] for i in remaining_ids), final=True)
        if chunk or not continuation:
            yield continuation + chunk


def read_exact(file, size):
    data = file.read(size)
    if len(data) != size:
        raise ValueError("Truncated SLVE checkpoint.")
    return data


def read_weight(file, parameter, transpose=False):
    data = bytearray(read_exact(file, parameter.numel() * 4))
    values = torch.frombuffer(data, dtype=torch.float32)
    if transpose:
        # C stores projection weights as (input, output). nn.Linear uses the reverse.
        parameter.copy_(values.reshape(parameter.shape[1], parameter.shape[0]).T)
    else:
        parameter.copy_(values.reshape(parameter.shape))


def read_norm(file, norm):
    read_weight(file, norm.weight)
    read_weight(file, norm.bias)


def read_attention(file, block):
    projections = (block.query, block.key, block.value, block.attention_out)
    for projection in projections:
        read_weight(file, projection.weight, transpose=True)
    for projection in projections:
        read_weight(file, projection.bias)
    read_norm(file, block.attention_norm)


def read_feed_forward(file, block):
    for projection in (block.ff_in, block.ff_out):
        read_weight(file, projection.weight, transpose=True)
        read_weight(file, projection.bias)


@torch.no_grad()
def load_checkpoint(path):
    if sys.byteorder != "little":
        raise RuntimeError("The SLVE checkpoint uses little-endian float32 weights.")
    with open(path, "rb") as file:
        magic, flags, vocab_size, context, reserved = struct.unpack("<4s4i", read_exact(file, 20))
        if magic != b"SLVE" or flags != SLVE_FEATURES or reserved != 1:
            raise ValueError("Expected a lil-Shakespeare combined SLVE checkpoint.")
        if not BASE_VOCAB <= vocab_size <= MAX_VOCAB or not 1 <= context <= 18918:
            raise ValueError("Invalid vocabulary size or context length in the checkpoint.")
        pairs = struct.iter_unpack("<2i", read_exact(file, (vocab_size - BASE_VOCAB) * 8))
        model = LilShakespeare(context, ByteBPE(list(pairs)))
        read_weight(file, model.embedding.weight)
        for block in model.blocks[:2]:
            read_attention(file, block)
        read_weight(file, model.output_bias)
        for block in model.blocks[:2]:
            read_feed_forward(file, block)
        for block in model.blocks[2:]:
            read_attention(file, block)
            read_feed_forward(file, block)
        for block in model.blocks:
            read_norm(file, block.ff_norm)
        read_norm(file, model.final_norm)
        # The auxiliary next-next-token head is needed during training only.
        read_exact(file, WIDTH * vocab_size * 4)
        if file.read(1):
            raise ValueError("Unexpected trailing data in the SLVE checkpoint.")
    return model.requires_grad_(False).eval()
