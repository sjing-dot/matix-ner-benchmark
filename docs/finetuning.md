# Stage 4.3.1 本地微调与评估

## 准备和干跑

在 macOS Terminal 中整段粘贴。每次打开新窗口都需要切换目录，运行 Python 的窗口还需要激活环境。

```sh
cd /Users/jingsiyu/Downloads/Intelmatix/matix-ner-benchmark
source /Users/jingsiyu/miniconda3/etc/profile.d/conda.sh
conda activate matix-ner-benchmark
python -c 'import platform,torch; print(platform.machine(),torch.__version__,"MPS",torch.backends.mps.is_available())'
python train.py --model saudi --device auto --dry-run
```

预期输出包含 `arm64` 和 `Dry run complete`。MPS 为 True 时 auto 优先选择 GPU，False 时选择 CPU。此阶段模型在 CPU 初始化，检查哈希、标签、长文本、重叠字段、原始字符位置和训练与推理分词一致性。干跑不调用模型前向、反向、优化器或开发集评估。沙箱中的 MPS 结果可能与本机 Terminal 不同。

## 一条命令训练 Saudi 并自动评估

干跑通过后单独执行以下命令。建议接通电源并关闭占用大量内存的程序。

```sh
caffeinate -i python train.py --model saudi --device auto --evaluate-after-training
```

使用本地缓存的固定版本。默认全参数 FP32、5 轮上限、微批 2、梯度累积 4、AdamW、学习率 2e-5、权重衰减 0.01、预热 10% 后线性下降、梯度裁剪 1、随机种子 42，按轮验证，连续两轮无改善提前停止。不启动额外数据加载进程。每轮使用全部 1,475 条可训练请求，尾批按实际条数加权。验证使用 295 条请求。保留带字段的空答案，排除零字段对照。V2 的语言和标注仍有待人工确认的内容。

全量运行默认使用 V2 分词。`--tokenizer original` 可以复现原分词检查。V2 中 125 条请求无法用原分词完整表示，因此训练前会报告无法对齐的批次并停止。开发评估 A 组保留原分词器。两套模型使用历史全字段映射，Saudi 折叠数字后映射回原文，Multi 使用历史字段前缀。原生训练样本使用 anchorless 记录监督，推理沿用已有结构化 request 接口。分词一致性不保证扁平解码可同时恢复嵌套值。验证损失在 eval 模式下计算，不含训练态额外记录损失，选模看验证 F1。

## 内存不足或 MPS 算子不支持时

先停止当前运行，再按需单独选一条启动新实验。训练过程中不会自动切换方式或设备。保持 MPS 默认内存保护。全量默认配置预留约 8.5 GiB 磁盘用于最佳权重、最新状态与写入期间的临时文件，实际峰值取决于优化器状态。磁盘空间和统一内存是不同的资源。

```sh
caffeinate -i python train.py --model saudi --batch-size 1 --gradient-accumulation 8 --gradient-checkpointing --evaluate-after-training
```

```sh
caffeinate -i python train.py --model saudi --batch-size 1 --gradient-accumulation 8 --training-method lora --evaluate-after-training
```

```sh
caffeinate -i python train.py --model saudi --device cpu --batch-size 1 --gradient-accumulation 8 --evaluate-after-training
```

LoRA 使用安装的 GLiNER2 和 PEFT，在编码器上设置秩 8、alpha 16、dropout 0.05。`--training-method partial` 训练最后两层编码器与提取头，`--training-method frozen` 只训练提取头。冻结编码器时省略 `--gradient-checkpointing`。所有方法都保存完整状态字典，用原始固定配置重建模型。没有执行设备实测训练，以上方式的速度和峰值内存需要实际运行验证。

## 监控与恢复

另开 Terminal，训练开始时会打印实际运行目录。以下命令选取最新编号的 Saudi 目录，首次为 run_001。

```sh
cd /Users/jingsiyu/Downloads/Intelmatix/matix-ner-benchmark
RUN=$(ls -d results/finetuning/saudi/run_* | sort | tail -n 1)
echo "$RUN"
cat "$RUN/status.json"
tail -f "$RUN/training.log"
```

在监控窗口按 Ctrl+C 只会退出 tail。训练窗口按一次 Ctrl+C 会请求在下一次安全更新边界保存并退出。验证期间会先完成本轮验证，校准期间可从最后一个训练状态重做校准。强行中断可能回退到上一次完整保存。默认在首次更新、每 100 次优化器更新和每轮结束保存，可用 `--save-every` 调整。日志里的训练速度与 ETA 按批次估算，额外的验证、校准和基准评估另计。使用原环境、模型和设备恢复。

```sh
caffeinate -i python train.py --model saudi --resume --evaluate-after-training
```

自动选择有完整状态且尚未冻结选择结果的最新编号。也可指定 `--resume results/finetuning/saudi/run_001`。首次状态保存之前失败时需要重新开始。新运行使用独立编号。`--output-dir` 指定编号目录的上级目录，自定义位置的评估用 `--run-dir`。

## 评估与回传

训练结束后，按照固定原阈值下的合成验证集归一化 Micro F1 选择最佳轮次。重新加载最佳权重在 CPU 上用合成验证集选择 F1 最优阈值和缺失字段 FPR ≤ 5% 下的最优阈值。若没有满足约束的候选点则停止，避免把开发集用于校准。保存 `selection.json` 后，自动评估在新进程运行，也可手动执行。

```sh
caffeinate -i python evaluate_finetuned.py --model saudi
```

未指定目录时使用最新已冻结运行。指定某次运行可执行 `python evaluate_finetuned.py --run-dir results/finetuning/saudi/run_001`。重复评估保留原目录，另建 `evaluation_002` 等。评估使用 4 个 CPU 线程、每组 10 条预热调用、同一原始评估器和 273 条开发归档。Multi 的历史上下文来自已归档的 new / updated 标签，归档中没有完整的前轮原值。评估比较 A 原权重原分词、B 原权重 V2 分词、C 微调权重原阈值、D 校准阈值、E 保守阈值。B 到 C 衡量微调贡献。A 的逐条预测与历史不一致时保留结果并报错。配对自举固定 202 组和 5,000 次重采样。开发集结果属于回顾性评估。

```sh
RUN=$(ls -d results/finetuning/saudi/run_* | sort | tail -n 1)
ls "$RUN"
ls "$RUN/evaluation"
cat "$RUN/evaluation/report.md"
```

优先提供 `evaluation/summary.json` 和 `evaluation/report.md`。要做字段分析再提供 `slot_metrics.csv`、`capability_metrics.csv` 和 `error_transitions.csv`。如果失败，提供 `status.json` 和脱敏后的 `training.log` 末尾。无需传权重、私有数据或逐条预测。所有默认输出由 Git 忽略。

## 未来独立运行 Multi

```sh
python train.py --model multi --dry-run
caffeinate -i python train.py --model multi --device auto --evaluate-after-training
```

两条命令分开执行。Multi 缓存的旧版特殊词元配置由安装的加载器兼容处理。训练 Saudi 不会触发 Multi。
