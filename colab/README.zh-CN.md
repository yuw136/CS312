# 在 Colab 做 Assignment 1

使用 `colab_notebooks/A1_Colab.ipynb`（与 `colab/A1_Colab.ipynb` 同步生成）。
Notebook 负责 setup、选择实验、启动和 W&B 上传；你在各题 `.py` 中编辑
`RUNS` 和 `analyze(runs)`。训练直接使用 Colab GPU，不需要 Modal。

## 代码上传位置

在仓库根目录运行 `python -m colab.prepare_upload`，将生成的
**`colab_notebooks/CS312-code.zip`** 上传到 **`MyDrive/CS312/code/CS312-code.zip`**。
Notebook 第 1 步首次解压后，可编辑目录如下：

```text
我的云端硬盘 / CS312 / code / CS312 /
├── train.py
├── modeling.py
├── colab/
└── experiments/a1_basics/
    ├── pilot.py
    ├── p1_hyperparameters.py
    └── ...
```

在 Colab 文件面板中，对应 `/content/drive/MyDrive/CS312/code/CS312/`。
双击 `.py` 编辑、保存，然后回到 notebook 启动。也可以直接上传完整代码文件夹到这个位置。
重复 setup 不会覆盖已有工作目录；重新上传 ZIP 也不会自动更新已有目录。
需要更新代码时，主动替换工作目录中的对应文件。

代码包仅包含 Python 和依赖配置文件，不包含 `.git`、虚拟环境、数据、日志、API key 文件或 notebook 输出。

## 首次运行

1. 上传代码包和 notebook，先使用 CPU runtime；第 1 步挂载 Drive、打开代码目录。
2. 在 Colab Secrets 中添加 `WANDB_API_KEY` 并允许 notebook 访问；第 2 步填写
   `WANDB_ENTITY`（账号/团队标识）和 `WANDB_PROJECT`，安装依赖并登录。
3. 第 3 步勾选下载开关，准备约 19.7 GB 的公开数据。已有旧版 notebook 的 Drive
   数据可以复用。下载器保留文件大小与 SHA-256 校验。
4. 切到 GPU runtime，重跑第 1–2 步，再运行第 4 步检查 GPU、复制数据。
5. 第 5 步先选择 `experiments.a1_basics.pilot`，第 6 步预览，第 7 步勾选并启动。
6. 在 W&B 检查训练曲线，然后运行第 8 步上传分析图。

训练使用 Colab 的 CUDA PyTorch，不执行仓库的 `uv sync`。运行精度在 notebook 中明确设置，
`MICRO_BATCH_SIZE=0`（默认）在启动时读取所选 run 的 `batch_size`，整批处理，不做梯度累积。
设为正数时，它指定每次前向处理序列数的上限，实际有效 batch 仍来自 `.py`。
当 batch size 不能被该正数整除时，runner 使用两者的最大公约数作为 microbatch size。
第 6 步预览会显示各 run 的 `batch`、实际 `microbatch` 和 `accumulation`，无需启动训练即可核对。
实际精度和梯度累积配置会打印并记录。GPU、精度和梯度累积都会影响耗时，
不能把 Modal H100 的约十分钟直接当作 Colab 的耗时。

## 每次实验

修改 Drive 目录中的题目脚本，例如 P1 的 `RUNS`；保存后选择模块、索引和
`EXPERIMENT_ID`。同一组对照使用同一个标识，新一组实验换标识。
`RUN_INDICES` 留空时只跑 `RUN_INDEX`；填 `0,2,5` 指定多个索引，`1-11` 表示索引 1 到 11
（包含端点），`all` 表示所有配置。第 6 步显示待跑队列，第 7 步在同一个 runtime 中依次训练。
各配置共用本次启动的源码快照，但各自在独立进程中训练并创建新的 W&B run。
run 名称自动包含索引、学习率、weight decay、batch size、warmup 比例和 scheduler 名字，
例如 `p1-v1-r0-lr0.001wd0.1-bs64-wp0.01-schedlinear-时间戳-随机标识`。
`wp` 表示 warmup 比例；显式设置 `warmup_steps` 时额外添加 `ws` 步数，实际训练以步数为准。
`sched` 后是 `TrainConfig.lr_schedule` 的值。第 6 步的 `label`
显示名称中的参数部分；索引仍须使用整数，不能用参数标签代替。
失败或停止时不再启动后续任务；runtime 结束后队列不会在后台继续。
重复启动会重新训练，不自动跳过完成的索引；如果 0 已完成，用 `1-11` 继续其余配置。
本版本不保存中途 checkpoint，也不恢复中断训练。脚本的 `save_model=True` 时仍保存最终模型。

每次预览、训练和分析都在新 Python 进程中读取最新源码，不复用 notebook 的模块缓存。
训练和分析的源码快照 ZIP 保存在 `MyDrive/CS312/a1/source_snapshots/`，路径记录在 W&B notes。
运行中的进程使用独立的 `/content` 快照，不受之后编辑 Drive 文件影响。

Modal 入口仍可用：在电脑上执行 `uv run python -m experiments.a1_basics.p1_hyperparameters`
时调用原来的 Modal launcher；Colab 公共 runner 读取同一个 `RUNS`，调用本地 trainer。

## 各题如何编写分析

每个题目文件暴露以下接口；只改分析函数后，可直接重新运行 notebook 第 8 步，不必训练：

```python
def analyze(runs):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    for run in runs:
        rows = [row for row in run["history"] if "val_loss" in row]
        ax.plot([row["optimizer_step"] + 1 for row in rows],
                [row["val_loss"] for row in rows], label=run["name"])
    ax.set(xlabel="Optimizer updates", ylabel="Validation loss")
    ax.legend()
    return {"validation_comparison": fig}
```

`runs` 来自 W&B 中相同模块、相同 `EXPERIMENT_ID` 下已完成的训练。每条记录包含：

| 字段 | 内容 |
|---|---|
| `name` / `id` / `url` | 训练 run 名称、ID、在线链接 |
| `config` | 实际执行的训练配置 |
| `summary` | W&B 汇总指标 |
| `history` | 按 `optimizer_step` 合并并排序的完整指标历史 |

`analyze(runs)` 返回 `{名称: 对象}`，支持 Matplotlib Figure、W&B Table/图表、Plotly Figure 或标量。
公共 runner 创建独立分析 run、上传并打印链接。脚本中不需要 `wandb.login()`、
`wandb.init()` 或 `savefig()`。

各题已提供基础分析入口：P1/P4/P5 为 loss 曲线，P2 为已观测的规模与 loss 关系，
P3 为重复实验的末端 loss 分布，P6 为开始、中间、结束的模块 RMS。
这些是作业的分析起点；拟合、预测、额外干预及解释仍由你按题意完成。
默认 RMS 日志不保存全部 activation；原始激活散点图需要脚本中的额外采集函数。
`TrainConfig.metric_loggers` 中的自定义函数会保留并由训练器调用。

## 结果位置

| 内容 | 位置 |
|---|---|
| 可编辑代码 | `MyDrive/CS312/code/CS312/` |
| 源码快照 | `MyDrive/CS312/a1/source_snapshots/` |
| 最终模型（启用保存时） | `MyDrive/CS312/a1/models/<run_name>/` |
| 配置、训练指标、RMS、分析图和表格 | W&B 项目和各 run 的 Workspace |
| 上传缓存和训练临时文件 | Colab `/content/cs312/` |

分析不在 Drive 保存 PNG/CSV。W&B SDK 自身仍使用 Colab 临时磁盘缓存上传内容。
在线分析可以单独在 CPU runtime 运行：只需第 1–2 步、选择实验的第 5 步和第 8 步。

## 维护与验证

```powershell
python -m colab.build_notebook
python -m colab.prepare_upload
python -m unittest tests.test_colab_a1 tests.test_a1_analysis tests.test_colab_workspace tests.test_a1_rendering -v
```

生成器同时更新两份 notebook。自动检查覆盖新进程读取脚本、代码打包、W&B 路由、
分析数据处理及 notebook 代码语法。安装 Matplotlib 和 W&B 后，最后一项还会用模拟数据
实际渲染各题图表，并在 W&B offline 模式中验证序列化；未安装则跳过这一项。
真实 Colab GPU 和 W&B 在线上传需用你的账号运行 pilot 验证。
