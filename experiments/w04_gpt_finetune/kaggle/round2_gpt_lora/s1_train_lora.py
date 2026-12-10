"""GPT-SoVITS GPT 部分的 LoRA 微调（在 GPT-SoVITS 仓库根目录、gsv 环境下运行）。

与官方 s1_train.py 相同：配置文件（s1longer-v2.yaml 改写）、数据模块、训练循环（每 4 个 batch 更新一次）、
fp16 混合精度、随机种子。不同：
  - 原参数全部冻结，只训练 gpt_lora.inject_lora 注入的 LoRA 参数；
  - 优化器改为 AdamW。官方的 ScaledAdam 按参数自身的幅值缩放更新量，LoRA 的 B 矩阵初始为 0，用它几乎不更新；
  - 学习率：前 warmup 次更新线性升到 lr，之后保持不变；
  - 单卡训练：与官方相同用 DDP 策略（数据模块的 DistributedBucketSampler 需要进程组），设备数固定为 1。
训练结束后把 LoRA 合并回原权重，按官方格式保存 {"weight": 半精度 state_dict, "config": ..., "info": ...}，推理代码不用改。
另存 <输出>.json：可训练参数量、耗时、显存峰值、每次更新的 loss。

用法：python s1_train_lora.py --config_file tmp_s1.yaml --out GPT_weights_v4/<名字>.ckpt [--rank 8 --alpha 16 --lr 1e-4]
"""
import argparse, json, os, sys, time
from pathlib import Path

import torch
from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.strategies import DDPStrategy

sys.path.insert(0, os.path.join(os.getcwd(), "GPT_SoVITS"))
from AR.data.data_module import Text2SemanticDataModule
from AR.models.t2s_lightning_module import Text2SemanticLightningModule
from AR.utils.io import load_yaml_config

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gpt_lora import count, inject_lora, merge_lora

ap = argparse.ArgumentParser()
ap.add_argument("--config_file", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--rank", type=int, default=8); ap.add_argument("--alpha", type=float, default=16)
ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--warmup", type=int, default=2)
ap.add_argument("--targets", default="attn,ffn")
a = ap.parse_args()


class LoRAModule(Text2SemanticLightningModule):
    def setup_lora(self):
        self.lora_params = inject_lora(self.model, r=a.rank, alpha=a.alpha, targets=tuple(a.targets.split(",")))
        self.losses = []

    def training_step(self, batch, batch_idx):
        super().training_step(batch, batch_idx)
        if batch_idx > 0 and batch_idx % 4 == 0:   # 与官方相同：这一步做了参数更新
            self.losses.append(round(float(self.trainer.callback_metrics.get("total_loss_step", float("nan"))), 4))

    def configure_optimizers(self):
        opt = torch.optim.AdamW(self.lora_params, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)
        sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(a.warmup, 1)))
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sch}}


config = load_yaml_config(a.config_file)
output_dir = Path(config["output_dir"]); output_dir.mkdir(parents=True, exist_ok=True)
seed_everything(config["train"]["seed"], workers=True)
model = LoRAModule(config, output_dir)          # 载入 pretrained_s1
model.setup_lora()
info = count(model.model, model.lora_params)
print("LoRA:", info, "rank", a.rank, "alpha", a.alpha, "lr", a.lr, "targets", a.targets, flush=True)

data = Text2SemanticDataModule(config, train_semantic_path=config["train_semantic_path"],
                               train_phoneme_path=config["train_phoneme_path"])
os.environ["MASTER_ADDR"] = "localhost"; os.environ["USE_LIBUV"] = "0"
trainer = Trainer(max_epochs=config["train"]["epochs"], accelerator="gpu", devices=1, precision=config["train"]["precision"],
                  strategy=DDPStrategy(process_group_backend="nccl"),
                  limit_val_batches=0, num_sanity_val_steps=0, logger=False, enable_checkpointing=False,
                  benchmark=False, use_distributed_sampler=False)
torch.cuda.reset_peak_memory_stats(); t0 = time.time()
trainer.fit(model, data)
elapsed = round(time.time() - t0, 2); peak = int(torch.cuda.max_memory_allocated() // 2**20)

merge_lora(model.model)
out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
ep = config["train"]["epochs"]
torch.save({"weight": {k: v.half() for k, v in model.state_dict().items()}, "config": config,
            "info": f"GPT-LoRA-r{a.rank}-e{ep}"}, out)
meta = {**info, "rank": a.rank, "alpha": a.alpha, "lr": a.lr, "warmup": a.warmup, "targets": a.targets, "epochs": ep,
        "updates": len(model.losses), "elapsed_sec": elapsed, "peak_alloc_mib": peak, "loss_per_update": model.losses,
        "weights": str(out)}
Path(str(out) + ".json").write_text(json.dumps(meta, indent=1), "utf-8")
print("SAVED", out, json.dumps({k: v for k, v in meta.items() if k != "loss_per_update"}), flush=True)
