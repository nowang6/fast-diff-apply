## SFT training (Qwen2.5-Coder + FastApply)

依赖与虚拟环境由 `uv` 管理。在项目根目录执行：

```bash
source .venv/bin/activate
```

**试跑（少量样本、短序列）：**

```bash
python train_sft.py --max_samples 50 --max_seq_length 2048 --num_train_epochs 1 --output_dir outputs/smoke-sft
```

**全量训练（可调 `--max_seq_length`、`--max_token_count` 控制显存）：**

```bash
python train_sft.py --max_seq_length 4096 --output_dir outputs/qwen-fastapply-sft
```

默认读取本地 `Qwen2.5-Coder-1.5B/` 与 `FastApply-dataset-v1.0/*.parquet`。更多参数见 `python train_sft.py --help`。

### 精度说明

混合精度训练时，各组件常用精度与取舍如下（与 Hugging Face Trainer / Accelerate 等栈的常见行为一致）。

| 组件 | 推荐精度 | 原因 |
| --- | --- | --- |
| 主权重 (Master) | FP32 | 保留高精度副本，确保微小更新有效，避免参数更新「被吞掉」。 |
| 计算权重 (Compute) | BF16（首选）/ FP16 | BF16 指数位多，无溢出风险；FP16 则需配合损失缩放，现多被 BF16 取代。 |
| 梯度 | FP32 | 降低累积误差，保障大模型长距离依赖下的收敛稳定性。 |
| 优化器状态 | FP32 | 动量与方差需精确累积，半精度舍入会破坏二阶统计量，导致发散。 |

`train_sft.py` 在 CUDA 且硬件支持 BF16 时启用 `bf16=True`（否则回退 float32），前向与损失以半精度计算；优化器状态与梯度累积通常仍以 FP32 为主，与上表一致。
