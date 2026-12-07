# Freeform + MOMENT Time-Image Stagewise

## TimeMoE + Hugging Face Trainer

如果你现在只想训练 freeform 的时间信号，不想保留 `MOMENT + 图像 + 分阶段` 的复杂设置，直接用下面这套更简单的入口：

```bash
pip install torch transformers==4.40.1 accelerate scipy matplotlib
cd freeform_train/Timer
python train_timemoe_hf.py --eval_on_test
```

默认配置：

- 模型：`Maple728/TimeMoE-200M`
- 数据：`../../dataset/freeform_data.mat`
- 任务：`400 -> 800` freeform 单变量 forecasting
- 训练方式：纯 Hugging Face `Trainer`
- 默认使用第 `0` 个通道；如果想把 3 个通道取均值，额外加 `--use_mean`

常用可选项尽量只保留几个：

```bash
python train_timemoe_hf.py \
  --channel 1 \
  --epochs 20 \
  --batch_size 4 \
  --learning_rate 2e-5 \
  --output_dir ./models_timemoe_hf
```

测试和画图：

```bash
python test_timemoe_hf.py --model_dir ./models_timemoe_hf --split test --sample_index 0
```

说明：

- 训练时会用前 `400` 点的均值和方差做归一化，再预测后 `800` 点，避免 target 泄漏。
- `Trainer` 里只对 forecast 区间计算 loss，context 区间不计入损失。
- 训练完成后会保存 `run_meta.json` 和 `forecast_metrics.json`。

## Sundial + Hugging Face Trainer

如果我们改用 `thuml/sundial-base-128m`，现在也有一套更稳的入口。默认直接走仓库里已经带着自定义代码的本地 backbone：

```bash
pip install torch transformers accelerate scipy matplotlib
cd freeform_train/Timer
python train_sundial_hf.py --eval_on_test
```

这套现在按 `200 -> 200 -> 200 -> 200` 的 rollout 训练和预测：

- 训练窗口：`0:400 -> 400:600`
- 训练窗口：`200:600 -> 600:800`
- 训练窗口：`400:800 -> 800:1000`
- 训练窗口：`600:1000 -> 1000:1200`
- 推理时也是从前 400 点开始，连续滚动四次，每次预测 200 点
- 默认 `logging_steps=2000`，不会频繁刷屏
- 默认不在训练中途做 `eval/checkpoint`，训练结束后再统一保存，避免 Sundial 自定义模型在 HF 中途保存后恢复训练时报错

常用参数：

```bash
python train_sundial_hf.py \
  --batch_size 4 \
  --learning_rate 1e-5 \
  --output_dir ./models_sundial_hf
```

测试与画图：

```bash
python test_sundial_hf.py --model_dir ./models_sundial_hf --split test --sample_index 0
```

使用 [MOMENT-1-large](https://huggingface.co/AutonLab/MOMENT-1-large) 作为时间序列 encoder，同时使用 freeform 的 `structure img` 作为第二模态，在 freeform 数据上做 **分段式 forecasting**：

- Stage 1: `400 -> 200`
- Stage 2: `200 -> 200`
- Stage 3: `200 -> 200`
- Stage 4: `200 -> 200`

验证和测试时按 rollout 顺序拼成完整 `800` 点输出。

## 依赖

```bash
pip install momentfm peft
```

推荐 Python 3.11。保留了 LoRA 接口，但若当前 `momentfm` 依赖栈与 `peft` 不兼容，脚本会自动退回 full fine-tune。

## 数据

- 与 `../Stru+time` 相同：`../../dataset/freeform_data.mat`，时间序列变量为 `train` / `test`，结构图变量为 `img_train` / `img_test`。
- 输入长度 400，预测长度 800（与 Stru+time 的 target 一致）。

## 运行

在项目根目录或本目录下：

```bash
cd freeform_train/Timer
python train.py --mat_path ../../dataset/freeform_data.mat --stage_epochs 20,20,20,20 --batch_size 32
```

测试并画图：

```bash
python test.py --weights_dir ./models_moment_time_img_stagewise --split test --sample_index 0
```

可选参数：

- `--channel 0`：使用第 0/1/2 通道（默认 0）
- `--use_mean`：使用三通道均值作为单变量序列
- `--img_norm minmax`：结构图归一化方式；可选 `none`
- `--model_name AutonLab/MOMENT-1-large`：MOMENT 模型名
- `--save_dir ./models_moment_time_img_stagewise`：保存模型权重和日志的目录
- `--stage_epochs 50,50,50,50`：四个阶段各训练多少个 epoch
- `--stage_lrs 1e-4,1e-4,1e-4,1e-4`：四个阶段 head 的学习率
- `--backbone_lr 1e-5`：MOMENT encoder 的学习率
- `--img_lr 1e-4`：image encoder 的学习率
- `--weight_decay 1e-4`：AdamW 的权重衰减
- `--scheduler cosine`：学习率调度器；可选 `none`
- `--min_lr 1e-6`：cosine 调度的最小学习率
- `--tf_ratio 0.7`：训练后续阶段时，使用 GT 上一段而不是预测上一段的概率
- `--head_dropout 0.1`：每个阶段 head 的 dropout
- `--img_dropout 0.0`：image encoder 的 dropout
- `--skip_test`：训练结束后跳过自动 test
- **LoRA**（默认开启）：`--no_lora` 关闭 LoRA、改为全量微调
- `--full_finetune`：显式使用全量微调；语义上等同于关闭 LoRA
- `--lora_r 16`：LoRA 秩；`--lora_alpha 32`：LoRA 缩放；`--lora_dropout 0.05`
- `--lora_target "q_proj,v_proj"`：指定要加 LoRA 的模块（默认：attention + MLP 的 linear）

## 说明

- 训练时每个 epoch 只优化当前 active stage，但验证和测试都会做完整 rollout，并汇报 `L1/L2/L3/L4/concat`。
- 保存时会把整套 `StagewiseMOMENTTimeImgForecaster` 权重和元信息存到 `weights_dir` 下，`test.py` 会自动重建并加载。
- MOMENT 在这里作为时间序列 encoder 使用；`structure img` 通过 CNN encoder 编成 image embedding，再和 MOMENT embedding 融合。
- 时间序列部分仍然按单通道或三通道均值转为单变量。
- 这是对 MOMENT encoder 的 stagewise multimodal forecasting 适配，训练方式更接近 `Stru+time`。
