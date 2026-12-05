# A1 P4：随机性放大实验

从仓库根目录运行命令。Modal 账号、`main` 环境及数据 Volume 仍沿用项目现有配置；无需重新上传数据。这个模块无参数运行时只展示计划，带 `launch` 才会提交 GPU 训练。

如果提交时出现 `VersionError`，提示镜像构建版本 `2026.10` 不受支持，需要更新项目锁文件及 `.venv`，仅运行全局 `pip install --upgrade modal` 不会更新 `uv run` 使用的锁定版本：

```powershell
uv lock --upgrade-package modal
uv sync
uv run python -c "import importlib.metadata as m; print(m.version('modal'))"
```

项目使用 `modal>=1.6.3,<1.7`：1.6.3 起支持该构建版本，1.6.x 仍兼容项目的本地 Python 3.10；远端镜像使用 Python 3.11。参见 [Modal 构建版本说明](https://modal.com/docs/guide/migrate-image-builder) 和 [SDK 版本说明](https://modal.com/docs/sdk/py/releases)。

## 实验设计

正式实验共 **15 次**，所有实验固定 d8、600,000 条序列、有效 batch 64、学习率 0.003、linear 调度、dropout 0、model/data seed 42、确定性计算，以及 H100。每次训练 9,375 个 optimizer updates。

| 索引 | 分组 | 扰动数量 N | 扰动时刻 T | 用途 |
|---|---|---:|---:|---|
| 0 | a | 0 | — | 基准 |
| 1 | a | 0 | — | 完全相同的重复基准，检验运行间残余差异 |
| 2、3、4 | a | 1、4、16 | 0 | 比较早期微小数据改动对最终 loss 的影响 |
| 5、6、7 | b | 1、4、16 | 1000 | 同一时刻比较扰动数量 |
| 8、9、10 | b | 1、4、16 | 4000 | 同一时刻比较扰动数量 |
| 11、12、13 | b | 1、4、16 | 8000 | 比较较晚引入的扰动 |
| 14 | b | 64 | 4000 | 在中期扩展扰动数量范围 |

`T` 从 0 开始计数。例如 `T=1000` 表示完成前 1000 次更新后，在第 1001 次更新使用的 batch 上修改数据。仅修改该步第一个 microbatch 的第一条序列，从 token 索引 100 起连续改 N 个位置；原值不是 17 时改为 17，否则改为 18，确保恰好 N 个位置改变。之后恢复使用原始数据。修改的是本次 batch 的副本，不会改变持久化数据文件，也不会每一步重复扰动。

这将“扰动大小”具体定义为改变的 token 数量；它不是模型参数扰动的范数。对比不同 T 时，被修改的样本内容也会不同，因此不要把所有差异都归因于 T。更清晰的证据是在每个 T 内比较 N，并在同一条轨迹中观察扰动后步数增加时的差距。

两次基准应尽量一致，晚期扰动运行在 T 之前也应与基准一致。若已有明显差异，先检查软硬件、种子与确定性设置，再解释扰动效果。`deterministic=True` 不保证不同 GPU/软件版本间逐位一致。不要为各组改用不同种子。

## 预览与提交

查看所有配置，不会提交训练：

```powershell
uv run python -m experiments.a1_basics.p4_amplification plan
```

可选的两组短检查，只运行基准和 `N=1,T=0`，各停在 100 步。仍沿用正式 9,375 步的学习率计划，且仍需读取/准备默认数据。它有额外 GPU 成本，不计入上面的 15 次正式实验，结果使用独立名称，不能替代正式结论：

```powershell
uv run python -m experiments.a1_basics.p4_amplification plan --pilot --offline
uv run python -m experiments.a1_basics.p4_amplification launch --pilot --offline
```

正式实验分两批提交，默认每个启动器最多两组并行：

```powershell
uv run python -m experiments.a1_basics.p4_amplification launch --group a --offline
```

等上一批完成后再执行下面的命令，避免两个启动器各自占用两张 GPU：

```powershell
uv run python -m experiments.a1_basics.p4_amplification launch --group b --offline
```

或者一次提交完整 15 组，由同一个启动器限制并发：

```powershell
uv run python -m experiments.a1_basics.p4_amplification launch --group all --max-parallel-runs 2 --offline
```

`--offline` 只关闭 W&B；每步训练 loss 和定期验证 loss 仍写入结果 Volume。已配置 W&B Secret 时可去掉它，同时获得在线曲线。不能通过编辑 smoke 脚本来改变这里的 W&B 设置。

只提交指定配置时，索引是上表的全局索引，且必须属于所选分组：

```powershell
uv run python -m experiments.a1_basics.p4_amplification launch --group a --indices 0,2 --max-parallel-runs 1 --offline
```

默认实验标识为 `a1-p4-v1`。改变实验方案后，用 `--experiment-key a1-p4-v2` 为整组创建新名称，并在后续下载、分析命令中使用相同标识。重复提交同名实验会沿用现有完成/续训逻辑；不要把它当作独立重复实验。基准重复项已经有单独名称。

## 下载与分析

训练输出仍在 `volume-dl_alchemy` 的 `/ckpts/<run_name>/`。每组额外保存：

- `training_metrics_config.json`：完整实验配置、运行名称和计划步数。
- `history.jsonl`：每步训练 loss 和定期验证 loss。
- `training_metrics_summary.json`：完成状态及实际完成步数。

等任务完成后，只下载这些小文件，不下载模型权重或 checkpoint：

```powershell
uv run python -m experiments.a1_basics.p4_amplification download --output-dir ./outputs/p4_metrics
uv run python -m experiments.a1_basics.p4_amplification analyze --input-dir ./outputs/p4_metrics --output-dir ./outputs/p4
```

若只运行了 (a)，缺少 (b) 文件的提示正常；分析已有实验时必须包含索引 0 的基准。短检查的数据与正式数据分开下载和筛选：

```powershell
uv run python -m experiments.a1_basics.p4_amplification download --pilot --output-dir ./outputs/p4_pilot_metrics
uv run python -m experiments.a1_basics.p4_amplification analyze --experiment-key a1-p4-v1-pilot --input-dir ./outputs/p4_pilot_metrics --output-dir ./outputs/p4_pilot
```

输出包括按阅读顺序编号的分组图，以及 `p4_comparisons.csv`。所有差值仅使用两次实验共同记录的步数；续训导致的重复步取最新记录。CSV 中有符号差值为“当前实验减基准”，正值意味着 loss 更高。原始逐步数据仍保存在 `history.jsonl`。

扰动发生的那一批输入不同，所以该批的训练 loss 差距混合了输入变化与模型差异。配对曲线会排除这一步，后续 batch 的输入重新相同，适合观察模型轨迹的分离。验证集始终不变，验证 loss 可作为补充。最后一个 batch 的训练 loss 仍是 batch loss，不是整个训练集的平均 loss。

CSV 仅在两组都确认完成且终点一致时填写 `terminal_train_delta`；未完成或状态未知时只报告 `last_common_train_delta`，不要将它当作最终结果。晚期扰动前的最大差距也会导出，用来检查对照是否有效。只有一次固定扰动的每组不能估计统计方差；此设计测量的是固定控制下的配对差异及其随时间的变化。

## 怎么读分组图

整体 loss 都在下降，微小的配对差异很容易被纵轴范围和 batch 噪声淹没。新版按一个变量一次比较，建议按下面顺序阅读：

1. `01_terminal_deltas` 回答 (a)：最后差多少？每格写出最终 loss 的有符号差值，训练和验证分开显示。正数表示比基准高，负数表示比基准低；灰色缺失格表示没有运行该组合。最后一个训练点是一个 batch 的 loss，可能受该 batch 内容影响，不应独自代表整条轨迹。
2. `02_timing_n1` 回答 (b) 的时间比较：固定只改一个 token，比较不同 T 后同样长的观察区间（正式实验为 1000 步），避免将“后面剩余步数少”混进比较。纵轴是绝对差，越大表示与基准分离越多，不表示 loss 一定变坏。
3. 后面的 `magnitude_t...` 图每张固定一个 T，比对不同 N。全程趋势使用每 50 步的平均绝对差，局部图放大扰动后的前 200 步。平均绝对差先逐点取绝对值，再平均；它不是有符号差的平均，也不是置信区间。各组形状真实接近时，曲线仍可能相近，不能为了视觉区分而人为平移。

先检查重复基准和扰动前的差值是否为 0，再判断：差距何时开始增大？是否持续增大、饱和或回落？同一 T 下增加 N 是否总让差距增大？不要只挑最高峰，结合持续多个步骤的趋势和最终验证 loss。

重新画现有结果不需要再训练。若要与旧总览图分开存放：

```powershell
uv run python -m experiments.a1_basics.p4_amplification analyze --input-dir ./outputs/p4_metrics --output-dir ./outputs/p4_readable
```

## 完整实验的统计与答题图

15 个正式 run 都完成后，可从已经下载的指标生成统计表及适合回答 (a)、(b) 的图，不需要连接 Modal 或再次训练：

```powershell
uv run python -m experiments.a1_basics.p4_statistics --input-dir ./outputs/p4_metrics --output-dir ./outputs/p4_report
```

输出包括每个 run 的 `run_statistics.csv`、分时间窗口的 `window_statistics.csv`，以及三张 PNG/SVG 图：`p4a_terminal` 比较最终训练差值与最后 500 步平均绝对差，`p4b_magnitude` 在统一的扰动后 1–1000 步内比较 N 和 T，`p4b_evolution` 用分开的面板展示 N=1 的时间演化。时间窗口长度不同，图上的窗口标签为分类标签；没有完整观测的窗口留空，不外推。

统计脚本要求完整的 15-run 设计、连续有限的训练 loss、相同验证步数、正确的扰动事件和一致的完成状态。`analysis_audit.json` 保存这些检查、对照差异及 45 个源文件的 SHA-256，便于追溯。CSV 中的 RMS 和中位数用于补充平均绝对差，所有数值均为当前固定 seed 的描述性统计；连续 batch 不是独立重复实验，不能据此构造跨 seed 的置信区间或显著性检验。

训练 loss 在该步 optimizer 更新前计算，验证 loss 在更新后计算。因此“最终训练 loss”具体指最后一次更新前的 minibatch loss；最终验证 loss 则评估已完成全部更新的模型。日志中的 learning rate 在 scheduler 更新后读取，是下一次更新的学习率，不应直接当作注入更新实际使用的学习率。
