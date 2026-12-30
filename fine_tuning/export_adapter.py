"""Write the trained adapters in the format vLLM loads next to the untouched base model: python3 export_adapter.py CHECKPOINT.pt FOLDER"""
import json, os, sys, torch
from safetensors.torch import save_file
ck, dst = sys.argv[1:3]; os.makedirs(dst, exist_ok=True); c = torch.load(ck); T = {}
for k, (A, B) in c["lora"].items():
    n = "base_model.model.backbone." + k.split(".", 1)[1]
    T[n + ".lora_A.weight"], T[n + ".lora_B.weight"] = A.contiguous(), B.contiguous()
save_file(T, dst + "/adapter_model.safetensors", metadata={"format": "pt"})
json.dump({"peft_type": "LORA", "task_type": "CAUSAL_LM", "r": c["r"], "lora_alpha": c["alpha"], "lora_dropout": 0.0, "bias": "none", "fan_in_fan_out": False, "inference_mode": True,
           "target_modules": sorted({k.split(".")[-1] for k in c["lora"]}), "base_model_name_or_path": "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"}, open(dst + "/adapter_config.json", "w"), indent=1)
print("adapter with", len(c["lora"]), "layers in", dst)
