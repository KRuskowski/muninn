#!/usr/bin/env python3
"""Writes the tiny test model of muninn-embed and its reference vectors.

A BERT encoder with random weights (2 layers, hidden size 32, 4 heads,
written out in PyTorch below),
small enough to commit (about 100 KB), in the layout muninn reads:
model.onnx, tokenizer.json, config.json. reference.json holds, for fixed
texts, the token ids of the Hugging Face tokenizer and the vectors of the
PyTorch model (each text alone, no padding), pooled from the first token
(cls) and by the mean of all tokens (mean), normalised. Tests in every
crate and in Python use the model without downloading anything, and
`crates/muninn-embed/tests/tiny.rs` checks muninn's vectors against the
reference.

  python -m venv /tmp/t && /tmp/t/bin/pip install torch tokenizers \
    onnx onnxruntime
  /tmp/t/bin/python scripts/tiny-onnx-model.py crates/muninn-embed/tests/data/tiny

The weights come from a fixed seed, but PyTorch versions may initialise
differently: commit the output of one run, and rerun only to change the
model.
"""

import json
import pathlib
import sys

WORDS = [
  "the", "a", "database", "vector", "search", "fast", "text", "model",
  "meaning", "keyword", "rust", "python", "agent", "note", "cat", "dog",
  ".", ",", "!", "?",
]

TEXTS = [
  "",
  "the cat",
  "a fast vector database for rust and python",
  "Meaning, not keywords! Search notes; the agent asks?",
  "zzzz qqqq xylophone",
  "the dog the cat the dog the cat the dog the cat the dog the cat",
  "1234567890",
  "ünïcödé çafé 向量",
  "x",
  "the dog " * 40,
]

def vocab():
  v = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + WORDS
  for c in "abcdefghijklmnopqrstuvwxyz0123456789":
    v += [c, "##" + c]
  return v

def tokenizer_json():
  special = lambda i, t: {
    "id": i, "content": t, "single_word": False, "lstrip": False,
    "rstrip": False, "normalized": False, "special": True}
  return {
    "version": "1.0",
    "truncation": None,
    "padding": None,
    "added_tokens": [special(i, t) for i, t in
                     enumerate(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"])],
    "normalizer": {"type": "BertNormalizer", "clean_text": True,
                   "handle_chinese_chars": True, "strip_accents": None,
                   "lowercase": True},
    "pre_tokenizer": {"type": "BertPreTokenizer"},
    "post_processor": {
      "type": "TemplateProcessing",
      "single": [{"SpecialToken": {"id": "[CLS]", "type_id": 0}},
                 {"Sequence": {"id": "A", "type_id": 0}},
                 {"SpecialToken": {"id": "[SEP]", "type_id": 0}}],
      "pair": [{"SpecialToken": {"id": "[CLS]", "type_id": 0}},
               {"Sequence": {"id": "A", "type_id": 0}},
               {"SpecialToken": {"id": "[SEP]", "type_id": 0}},
               {"Sequence": {"id": "B", "type_id": 1}},
               {"SpecialToken": {"id": "[SEP]", "type_id": 1}}],
      "special_tokens": {
        "[CLS]": {"id": "[CLS]", "ids": [2], "tokens": ["[CLS]"]},
        "[SEP]": {"id": "[SEP]", "ids": [3], "tokens": ["[SEP]"]},
      },
    },
    "decoder": {"type": "WordPiece", "prefix": "##", "cleanup": True},
    "model": {"type": "WordPiece", "unk_token": "[UNK]",
              "continuing_subword_prefix": "##",
              "max_input_chars_per_word": 100,
              "vocab": {t: i for i, t in enumerate(vocab())}},
  }

HIDDEN, LAYERS, HEADS, FFN, POSITIONS = 32, 2, 4, 64, 64

def tiny_bert_class():
  import torch
  from torch import nn

  class TinyBert(nn.Module):
    """BERT, written out: what Hugging Face's BertModel computes, with
    the attention mask applied by hand so the ONNX graph handles padded
    batches of any length."""

    def __init__(self, vocab_size):
      super().__init__()
      self.word = nn.Embedding(vocab_size, HIDDEN)
      self.pos = nn.Embedding(POSITIONS, HIDDEN)
      self.typ = nn.Embedding(2, HIDDEN)
      self.norm = nn.LayerNorm(HIDDEN, eps=1e-12)
      self.layers = nn.ModuleList([nn.ModuleDict({
        "qkv": nn.Linear(HIDDEN, 3 * HIDDEN),
        "out": nn.Linear(HIDDEN, HIDDEN),
        "norm1": nn.LayerNorm(HIDDEN, eps=1e-12),
        "up": nn.Linear(HIDDEN, FFN),
        "down": nn.Linear(FFN, HIDDEN),
        "norm2": nn.LayerNorm(HIDDEN, eps=1e-12),
      }) for _ in range(LAYERS)])
      with torch.no_grad():
        for p in self.parameters():
          if p.dim() > 1:
            p.normal_(0.0, 0.25)
          else:
            p.uniform_(-0.2, 0.2)
        for n in [self.norm] + [l[k] for l in self.layers
                                for k in ("norm1", "norm2")]:
          n.weight.add_(1.0)

    def forward(self, input_ids, attention_mask, token_type_ids):
      b, n = input_ids.shape
      positions = torch.arange(n, device=input_ids.device).unsqueeze(0)
      x = self.norm(self.word(input_ids) + self.pos(positions)
                    + self.typ(token_type_ids))
      # 0 where a key is a token, a large negative number where padding.
      bias = (1.0 - attention_mask.to(x.dtype))[:, None, None, :] * -1e9
      d = HIDDEN // HEADS
      for l in self.layers:
        q, k, v = l["qkv"](x).split(HIDDEN, dim=-1)
        heads = lambda t: t.view(b, n, HEADS, d).transpose(1, 2)
        q, k, v = heads(q), heads(k), heads(v)
        a = torch.softmax(q @ k.transpose(-1, -2) / d ** 0.5 + bias, dim=-1)
        ctx = (a @ v).transpose(1, 2).reshape(b, n, HIDDEN)
        x = l["norm1"](x + l["out"](ctx))
        x = l["norm2"](x + l["down"](
          torch.nn.functional.gelu(l["up"](x))))
      return x

  return TinyBert

def main():
  out = pathlib.Path(sys.argv[1])
  out.mkdir(parents=True, exist_ok=True)
  import tokenizers
  import torch

  torch.manual_seed(51)
  model = tiny_bert_class()(len(vocab())).eval()
  (out / "tokenizer.json").write_text(json.dumps(tokenizer_json()))
  config = {
    "model_type": "bert", "hidden_size": HIDDEN, "num_hidden_layers": LAYERS,
    "num_attention_heads": HEADS, "intermediate_size": FFN,
    "hidden_act": "gelu", "max_position_embeddings": POSITIONS,
    "type_vocab_size": 2, "vocab_size": len(vocab()),
    "layer_norm_eps": 1e-12, "pad_token_id": 0}
  (out / "config.json").write_text(json.dumps(config, indent=1,
                                               sort_keys=True) + "\n")

  ids = torch.tensor([[2, 20, 21, 22, 23, 24, 3], [2, 21, 22, 23, 24, 25, 3]],
                     dtype=torch.int64)
  torch.onnx.export(
    model, (ids, torch.ones_like(ids), torch.zeros_like(ids)),
    str(out / "model.onnx"), dynamo=False, opset_version=17,
    input_names=["input_ids", "attention_mask", "token_type_ids"],
    output_names=["last_hidden_state"],
    dynamic_axes={n: {0: "batch", 1: "sequence"} for n in
                  ["input_ids", "attention_mask", "token_type_ids",
                   "last_hidden_state"]})

  tok = tokenizers.Tokenizer.from_file(str(out / "tokenizer.json"))
  tok.enable_truncation(max_length=64)
  try:
    import onnxruntime
    check = onnxruntime.InferenceSession(str(out / "model.onnx"))
  except ImportError:
    check = None
  ref = {"generator": "scripts/tiny-onnx-model.py",
         "torch": torch.__version__, "max_tokens": 64, "texts": TEXTS,
         "token_ids": [], "cls": [], "mean": []}
  with torch.no_grad():
    for t in TEXTS:
      ids = tok.encode(t).ids
      x = torch.tensor([ids], dtype=torch.int64)
      h = model(x, torch.ones_like(x), torch.zeros_like(x))[0]
      cls = torch.nn.functional.normalize(h[0], dim=0)
      mean = torch.nn.functional.normalize(h.mean(0), dim=0)
      if check is not None:
        got = check.run(None, {
          "input_ids": x.numpy(), "attention_mask": x.numpy() * 0 + 1,
          "token_type_ids": x.numpy() * 0})[0][0]
        diff = float(abs(got - h.numpy()).max())
        assert diff < 1e-4, f"ONNX and PyTorch differ by {diff} on {t!r}"
      ref["token_ids"].append(ids)
      ref["cls"].append([float(v) for v in cls])
      ref["mean"].append([float(v) for v in mean])
  (out / "reference.json").write_text(json.dumps(ref) + "\n")
  for f in sorted(out.iterdir()):
    print(f.name, f.stat().st_size)

if __name__ == "__main__":
  main()
