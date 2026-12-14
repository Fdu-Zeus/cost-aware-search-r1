#!/usr/bin/env python3
"""Exercise the budget4 empty-token dtype repair using CPU tensors only.

Methods are loaded from their AST so this test never initializes verl/Ray/vLLM.
--tokenizer uses local tokenizer assets, without loading model weights or networking.
"""
import argparse
import ast
from array import array
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]


def extract(path, name, namespace, class_name=None):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    nodes = tree.body
    if class_name:
        nodes = next(n for n in nodes if isinstance(n, ast.ClassDef) and n.name == class_name).body
    node = next(n for n in nodes if isinstance(n, ast.FunctionDef) and n.name == name)
    module = ast.Module(body=[node], type_ignores=[])
    exec(compile(module, str(path), "exec"), namespace)
    return namespace[name]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer", type=Path, help="Optional original local Qwen tokenizer directory")
    args = parser.parse_args()
    gen = ROOT / "vendor/Search-R1-route-a1/search_r1/llm_agent/generation.py"
    namespace = {"torch": torch, "List": list}
    tokenize = extract(gen, "_batch_tokenize", namespace, "LLMGenerationManager")
    observe = extract(gen, "_process_next_obs", namespace, "LLMGenerationManager")
    boundary = extract(ROOT / "scripts/evaluate_route_a1.py", "integer_prompt_tokens", {"torch": torch})

    class EmptyFloatTokenizer:
        def __call__(self, texts, **kwargs):
            # Mirrors Transformers' inferred dtype for a batch with no token IDs.
            return {"input_ids": torch.tensor([[] for _ in texts])}

    holder = SimpleNamespace(tokenizer=EmptyFloatTokenizer(), config=SimpleNamespace(max_obs_length=512))
    assert holder.tokenizer([""])["input_ids"].dtype == torch.float32
    for texts in ([""], ["", ""]):
        for method in (tokenize, observe):
            empty = method(holder, texts)
            assert empty.dtype == torch.long and empty.shape == (len(texts), 0)
            prefix = torch.ones((len(texts), 2), dtype=torch.long)
            combined = torch.cat([prefix, empty], dim=1)
            assert combined.dtype == torch.long
            assert list(array("l", boundary(combined[0], torch.ones_like(combined[0])))) == [1, 1]
    try:
        boundary(torch.tensor([1.0, 2.0]), torch.ones(2))
    except AssertionError:
        pass
    else:
        raise AssertionError("Floating vLLM prompt IDs were accepted")
    original_empty_dtype = None
    if args.tokenizer:
        from transformers import AutoTokenizer
        holder.tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
        original_empty_dtype = str(holder.tokenizer([""], add_special_tokens=False, padding="longest", return_tensors="pt")["input_ids"].dtype)
        for texts in ([""], ["", ""], ["", "hello"]):
            for method in (tokenize, observe):
                result = method(holder, texts)
                assert result.dtype == torch.long and result.device.type == "cpu"
        plain = holder.tokenizer(["hello"], add_special_tokens=False, return_tensors="pt")["input_ids"]
        assert torch.equal(tokenize(holder, ["hello"]), plain)
    print({"status": "passed", "scope": "CPU empty/nonempty token dtype and integer-array boundary; no evaluation or model load", "original_local_tokenizer_empty_dtype": original_empty_dtype})


if __name__ == "__main__":
    main()
