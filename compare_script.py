import gc
import json
import os
from pathlib import Path

import click

os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
from math import ceil, floor

import torch
from torch import Tensor
from transformers import GPTNeoXForCausalLM


def torch_quantile(  # noqa: PLR0913 (too many arguments)
    tensor: Tensor,
    q: float | Tensor,
    dim: int | None = None,
    *,
    keepdim: bool = False,
    interpolation: str = "linear",
    out: Tensor | None = None,
) -> Tensor:
    r"""Improved ``torch.quantile`` for one scalar quantile.

    Arguments
    ---------
    tensor: ``Tensor``
        See ``torch.quantile``.
    q: ``float``
        See ``torch.quantile``. Supports only scalar values currently.
    dim: ``int``, optional
        See ``torch.quantile``.
    keepdim: ``bool``
        See ``torch.quantile``. Supports only ``False`` currently.
        Defaults to ``False``.
    interpolation: ``{"linear", "lower", "higher", "midpoint", "nearest"}``
        See ``torch.quantile``. Defaults to ``"linear"``.
    out: ``Tensor``, optional
        See ``torch.quantile``. Currently not supported.

    Notes
    -----
    Uses ``torch.kthvalue``. Better than ``torch.quantile`` since:

    #. it has no :math:`2^{24}` tensor `size limit <https://github.com/pytorch/pytorch/issues/64947#issuecomment-2304371451>`_;
    #. it is much faster, at least on big tensor sizes.

    """
    # Sanitization of: q
    q_float = float(q)  # May raise an (unpredictible) error
    if not 0 <= q_float <= 1:
        msg = f"Only values 0<=q<=1 are supported (got {q_float!r})"
        raise ValueError(msg)

    # Sanitization of: dim
    # Because one cannot pass  `dim=None` to `squeeze()` or `kthvalue()`
    if dim_was_none := dim is None:
        dim = 0
        tensor = tensor.reshape((-1, *(1,) * (tensor.ndim - 1)))

    # Sanitization of: inteporlation
    idx_float = q_float * (tensor.shape[dim] - 1)
    if interpolation == "nearest":
        idxs = [round(idx_float)]
    elif interpolation == "lower":
        idxs = [floor(idx_float)]
    elif interpolation == "higher":
        idxs = [ceil(idx_float)]
    elif interpolation in {"linear", "midpoint"}:
        low = floor(idx_float)
        idxs = [low] if idx_float == low else [low, low + 1]
        weight = idx_float - low if interpolation == "linear" else 0.5
    else:
        msg = (
            "Currently supported interpolations are {'linear', 'lower', 'higher', "
            f"'midpoint', 'nearest'}} (got {interpolation!r})"
        )
        raise ValueError(msg)

    # Sanitization of: out
    if out is not None:
        msg = f"Only None value is currently supported for out (got {out!r})"
        raise ValueError(msg)

    # Logic
    outs = [torch.kthvalue(tensor, idx + 1, dim, keepdim=True)[0] for idx in idxs]
    out = outs[0] if len(outs) == 1 else outs[0].lerp(outs[1], weight)

    # Rectification of: keepdim
    if keepdim:
        return out
    return out.squeeze() if dim_was_none else out.squeeze(dim)


def compare_weights(tensor1, tensor2, epsilon=None):
    """
    Compare two tensors and provide detailed statistics about their differences.
    Uses numpy.quantile for robust percentile calculation on large tensors.
    """
    import torch

    if tensor1.shape != tensor2.shape:
        raise ValueError(f"Shape mismatch: {tensor1.shape} vs {tensor2.shape}")

    if epsilon is None:
        dtype_epsilon = {
            torch.float16: 1e-3,  # fp16 machine epsilon ~9.77e-4
            torch.bfloat16: 1e-2,  # bfloat16 has even less precision for small values
            torch.float32: 1e-6,  # fp32 machine epsilon ~1.19e-7
            torch.float64: 1e-14,  # fp64 machine epsilon ~2.22e-16
        }
        epsilon = dtype_epsilon.get(tensor1.dtype, 1e-6)

    rtol = 1e-3 if tensor1.dtype in [torch.float16, torch.bfloat16] else 1e-5

    # Quick allclose check
    all_close = torch.allclose(tensor1, tensor2, rtol=rtol, atol=epsilon)

    # Calculate differences
    abs_diff = torch.abs(tensor1 - tensor2)

    # Relative difference with safe division
    denominator = torch.maximum(
        torch.abs(tensor1) + torch.abs(tensor2), torch.full_like(tensor1, epsilon)
    )
    rel_diff = abs_diff / denominator

    total_params = tensor1.numel()
    num_exact = (abs_diff < epsilon).sum().item()
    mean_abs = abs_diff.mean().item()
    mean_rel = rel_diff.mean().item()
    max_abs = abs_diff.max().item()
    max_rel = rel_diff.max().item()

    abs_diff_np = abs_diff.view(-1)
    rel_diff_np = rel_diff.view(-1)

    p99_abs = torch_quantile(abs_diff_np.float(), 0.99)
    p999_abs = torch_quantile(abs_diff_np.float(), 0.999)
    p99_rel = torch_quantile(rel_diff_np.float(), 0.99)

    stats = {
        "all_close": all_close,
        "p99_abs_diff": float(p99_abs.item()),
        "p999_abs_diff": float(p999_abs.item()),
        "p99_rel_diff": float(p99_rel.item()),
        "mean_abs_diff": mean_abs,
        "mean_rel_diff": mean_rel,
        "max_abs_diff": max_abs,
        "max_rel_diff": max_rel,
        "num_exact_matches": num_exact,
        "total_params": total_params,
        "exact_match_pct": 100 * num_exact / total_params,
        "dtype": str(tensor1.dtype),
        "epsilon": epsilon,
        "all_close_rtol": rtol,
        "all_close_atol": epsilon,
    }

    return stats


def pythia_checkpoint_sampling(max_steps=143000):
    checkpoints = set()

    # Very early steps
    early_steps = [0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
    checkpoints.update(early_steps)

    # Every 10k steps from 1k onwards
    regular = range(1000, max_steps + 1, 10000)
    checkpoints.update(regular)

    # Ensure we get the final checkpoint
    checkpoints.add(max_steps)
    checkpoints.add(93000)
    checkpoints.discard(91000)

    return sorted(list(checkpoints))


def read_already_done(dir):
    import json
    from pathlib import Path

    done_steps = set()
    files = Path(dir).glob("*.jsonl")
    for file in files:
        with open(file, "r") as f:
            for line in f:
                record = json.loads(line)
                done_steps.add(record["step"])
    return done_steps


if __name__ == "__main__":
    import gc
    import json
    import os

    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"

    import torch
    from transformers import GPTNeoXForCausalLM

    # MODELS = [
    #     "/home/baber/gpt-neox/hf-models/2.8b-deduped",
    #     "/home/baber/gpt-neox/neox-ckpt-hf/EleutherAI__neox-ckpt-pythia-2.8b-v1",
    #     "/home/baber/gpt-neox/neox-ckpt-hf/EleutherAI__neox-ckpt-pythia-2.8b-deduped-v1",
    #     "/home/baber/gpt-neox/neox-ckpt-hf/EleutherAI__neox-ckpt-pythia-2.8b-deduped",
    #     "/home/baber/gpt-neox/neox-ckpt-hf/EleutherAI__neox-ckpts-pythia-2.8b",
    #     "EleutherAI/pythia-2.8b",
    #     "EleutherAI/pythia-2.8b-v0",
    #     "EleutherAI/pythia-2.8b-deduped-v0",
    # ]

    # HF_MODELS = [
    #     "EleutherAI/pythia-2.8b",
    #     "EleutherAI/pythia-2.8b-v0",
    #     "EleutherAI/pythia-2.8b-deduped-v0",
    # ]
    # checkpoints = pythia_checkpoint_sampling(143000)
    # already_done = read_already_done("checkpoint_comparisons")
    # checkpoints = [ckpt for ckpt in checkpoints if ckpt not in already_done]
    SAVE_PATH = "/home/baber/gpt-neox/checkpoint_comparisons"
    os.makedirs(f"{SAVE_PATH}", exist_ok=True)
    _save_path = Path(SAVE_PATH)

    @click.command()
    @click.option("--step", type=int)
    @click.option("--cuda", type=int)
    def run_eval(step: int | None = None, cuda: int | None = None):
        assert step is not None, "Step must be provided"
        assert cuda is not None, "CUDA device must be provided"
        print(f"Processing checkpoint: {step}, on cuda:{cuda}")
        # for x1 in (pbar := tqdm(checkpoints, desc="Processing checkpoints")):
        x1 = step
        with (
            torch.inference_mode(),
            # open(
            #     f"/home/baber/gpt-neox/{save_path}/{str(x1.name) if isinstance(x1, Path) else x1.replace('/', '__')}_vs_{str(x2.name) if isinstance(x2, Path) else x2.replace('/', '__')}.jsonl",
            #     "w",
            # ) as f,
            open(f"{_save_path}/pythia-2.8b-{x1}.jsonl", "w") as f,
        ):
            try:
                model_1 = (
                    GPTNeoXForCausalLM.from_pretrained(
                        "EleutherAI/pythia-2.8b-deduped",
                        revision=f"step{x1}",
                        torch_dtype=torch.float16,
                        device_map=f"cuda:{cuda}",
                    )
                    .eval()
                    .state_dict()
                )
                model_2 = (
                    GPTNeoXForCausalLM.from_pretrained(
                        "EleutherAI/pythia-2.8b",
                        revision=f"step{x1}",
                        torch_dtype=torch.float16,
                        device_map=f"cuda:{cuda}",
                    )
                    .eval()
                    .state_dict()
                )
                for k1, k2 in zip(model_1.items(), model_2.items()):
                    if k1[0] != k2[0]:
                        raise ValueError(f"Key mismatch: {k1[0]} vs {k2[0]}")
                    results = compare_weights(k1[1], k2[1])
                    result_record = {
                        "weight_name": k1[0],
                        "step": x1,
                        **results,
                    }
                    f.write(json.dumps(result_record) + "\n")
                torch.cuda.empty_cache()
                gc.collect()
                torch.cuda.empty_cache()
            except Exception as e:
                print(f"Error processing checkpoint {x1}: {e}")
            except KeyboardInterrupt:
                print("Interrupted by user.")
                return
        # pbar.set_description(f"Last checkpoint: {x1}")


if __name__ == "__main__":
    run_eval()
