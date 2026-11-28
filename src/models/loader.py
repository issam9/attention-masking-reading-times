import logging
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


def get_model_slug(model_id: str) -> str:
    """Normalizes a Hugging Face model ID (e.g. 'Qwen/Qwen2.5-0.5B') to a filesystem slug."""
    return model_id.split("/")[-1].replace("-", "_").replace(".", "_").lower()


def load_model_and_tokenizer(model_id: str, device: torch.device):
    """Loads a causal LM and tokenizer in eval mode (fp16 on CUDA, fp32 on CPU)."""
    if isinstance(device, str):
        device = torch.device(device)
    logging.getLogger("transformers.modeling_utils").setLevel(logging.ERROR)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=dtype,
        device_map=device.type if device.type == "cuda" else None,
    )
    model.eval()
    return model, tokenizer
