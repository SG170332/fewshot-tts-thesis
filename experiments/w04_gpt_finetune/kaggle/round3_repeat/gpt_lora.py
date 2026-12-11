"""GPT-SoVITS GPT 部分（Text2SemanticDecoder）的 LoRA。

为什么不用 PEFT：GPT 的注意力层在训练时把 in_proj_weight 和 out_proj.weight 直接传给
F.multi_head_attention_forward，不经过 Linear.forward，PEFT 外挂在 Linear 上的 LoRA 对注意力层不起作用。
这里用 torch.nn.utils.parametrize 把权重本身改写成 W = W0 + (alpha / r) · B·A：
任何读取权重的地方（Linear.forward 或直接取 .weight / .in_proj_weight）拿到的都是带 LoRA 增量的权重。

作用位置（默认）：24 层的注意力 in_proj_weight（q、k、v 合在一个矩阵里）、out_proj，以及前馈层 linear1、linear2。
训练结束后 merge_lora() 把增量合并回原权重，模型恢复成原始结构，state_dict 与官方 ckpt 完全同构，推理代码不用改。
"""
import math

import torch
import torch.nn as nn
import torch.nn.utils.parametrize as P

TARGETS = {"attn": (("self_attn", "in_proj_weight"), ("self_attn.out_proj", "weight")),
           "ffn": (("linear1", "weight"), ("linear2", "weight"))}


class LoRADelta(nn.Module):
    """参数化：W -> W + scale · B @ A。B 初始化为 0，注入后模型输出与原模型完全相同。"""

    def __init__(self, out_features, in_features, r, alpha):
        super().__init__()
        self.r, self.scale = r, alpha / r
        self.lora_A = nn.Parameter(torch.empty(r, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, W):
        return W + (self.lora_B @ self.lora_A).to(W.dtype) * self.scale


def _get(mod, path):
    for p in path.split("."): mod = getattr(mod, p)
    return mod


def inject_lora(decoder, r=8, alpha=16, targets=("attn", "ffn")):
    """decoder: Text2SemanticDecoder（Text2SemanticLightningModule.model）。冻结全部原参数，返回 LoRA 参数列表。"""
    for p in decoder.parameters(): p.requires_grad_(False)
    params = []
    for layer in decoder.h.layers:
        for t in targets:
            for path, name in TARGETS[t]:
                mod = _get(layer, path); W = getattr(mod, name)
                d = LoRADelta(W.shape[0], W.shape[1], r, alpha).to(device=W.device, dtype=torch.float32)
                P.register_parametrization(mod, name, d)
                params += [d.lora_A, d.lora_B]
    return params


@torch.no_grad()
def merge_lora(decoder):
    """把 LoRA 增量合并进原权重并去掉参数化，恢复成与官方 ckpt 同构的模型。"""
    for layer in decoder.h.layers:
        for pairs in TARGETS.values():
            for path, name in pairs:
                mod = _get(layer, path)
                if P.is_parametrized(mod, name):
                    P.remove_parametrizations(mod, name, leave_parametrized=True)


def count(decoder, lora_params):
    n_lora = sum(p.numel() for p in lora_params)
    n_base = sum(p.numel() for n, p in decoder.named_parameters() if "lora_" not in n)
    return {"lora_params": n_lora, "base_params": n_base, "ratio": round(n_lora / n_base, 5)}
