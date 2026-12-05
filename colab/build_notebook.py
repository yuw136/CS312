"""Generate both copies of the Drive-code / W&B-online notebook."""

import json
from pathlib import Path
from textwrap import dedent


ROOT = Path(__file__).resolve().parent


def main():
    cells = []

    def markdown(source):
        cells.append({"cell_type": "markdown", "metadata": {},
                      "source": dedent(source).strip().splitlines(True)})

    def code(source):
        cells.append({"cell_type": "code", "execution_count": None, "metadata": {},
                      "outputs": [], "source": dedent(source).strip().splitlines(True)})

    markdown("""
    # CS312 A1：Drive 代码 → Colab 训练 → W&B 在线结果

    **工作代码固定放在 `MyDrive/CS312/code/CS312/`。**
    在 Colab 左侧文件栏打开其中的 `experiments/a1_basics/*.py`，编辑并保存：
    `RUNS` 定义实验，`analyze(runs)` 定义该题的计算和绘图。
    notebook 只负责环境、选择实验、启动和上传，不需要把超参数再抄到这里。

    首次把仓库生成的 **`colab_notebooks/CS312-code.zip`** 上传到
    **`MyDrive/CS312/code/CS312-code.zip`**，第 1 步会解压成工作目录。
    也可以直接上传完整代码文件夹到上述工作目录，里面应直接有 `train.py`、`colab/`、`experiments/`。
    后续 setup 会保留这个目录中的修改。若更新代码包，请主动替换工作目录中的文件。

    每次训练复制最新已保存的代码到 `/content`，并在 Drive 保存源码 ZIP 快照。
    每次启动都是新 run，不保存中途 checkpoint，也不续跑。
    loss、RMS 指标、分析图和表格上传 W&B；不往 Drive 导出 PNG/CSV。
    `.py` 中 `save_model=True` 时，最终模型仍存 Drive。

    **首次：CPU runtime 运行 1–3 准备数据；切换 GPU 后重跑 1–2，再运行 4–8。**
    数据约 19.7 GB，Drive 需留出数据和模型空间。Colab 使用预装的 CUDA PyTorch，
    可能与课程固定环境不同；先运行 `pilot` 检查完整流程。
    """)
    markdown("""
    ## 1. 挂载 Drive，打开你的代码工作目录

    下列路径对应 Google Drive 的“我的云端硬盘 / CS312 / code / CS312”。
    上传代码后运行本单元；以后直接编辑这个目录中的 `.py`。
    """)
    code(r'''
    import os
    import sys
    import json
    import subprocess
    from pathlib import Path
    from zipfile import ZipFile
    from google.colab import drive

    drive.mount("/content/drive")
    DRIVE_ROOT = Path("/content/drive/MyDrive/CS312")
    CODE_ROOT = DRIVE_ROOT / "code"
    SOURCE_REPO = CODE_ROOT / "CS312"
    # 只在工作目录尚不存在时解压，重复 setup 不覆盖你编辑的代码。
    if not SOURCE_REPO.exists():
        with ZipFile(CODE_ROOT / "CS312-code.zip") as archive:
            archive.extractall(CODE_ROOT)

    DATASET = "dclm_9p6m_ctx1024"
    DATA_REPO = "kothasuhas/dl_alchemy_seq9p6m_context1024"
    DRIVE_DATA = DRIVE_ROOT / "data" / DATASET
    LOCAL_ROOT = Path("/content/cs312")
    LOCAL_DATA = LOCAL_ROOT / "data" / DATASET
    RELEASE_FILE = DRIVE_ROOT / "data_release.json"
    DATA_REVISION_FILE = DRIVE_ROOT / "data_revision.json"
    MODEL_DIR = DRIVE_ROOT / "a1" / "models"
    SNAPSHOT_DIR = DRIVE_ROOT / "a1" / "source_snapshots"
    LOCAL_ROOT.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(SOURCE_REPO))
    from colab.workspace import make_snapshot, run_module

    os.environ.update(
        DL_ALCHEMY_DATA_DIR=str(LOCAL_DATA.parent),
        DL_ALCHEMY_MODEL_DIR=str(MODEL_DIR),
        DL_ALCHEMY_EPHEMERAL_DATA_DIR=str(LOCAL_ROOT / "tmp"),
        WANDB_DIR=str(LOCAL_ROOT / "wandb"),
    )
    Path(os.environ["WANDB_DIR"]).mkdir(parents=True, exist_ok=True)
    print("编辑代码:", SOURCE_REPO)
    print("最终模型:", MODEL_DIR)
    print("源码快照:", SNAPSHOT_DIR)
    ''')

    markdown("""
    ## 2. 依赖与 W&B 登录

    在 Colab 左侧 **Secrets（钥匙图标）** 添加 `WANDB_API_KEY`，打开本 notebook 的访问权限。
    填写下面的 entity（账号或团队标识）和项目名。每个新 runtime 运行一次即可；
    训练子进程会继承认证，不需要在每道题的脚本里登录。
    """)
    code(r'''
    #@title W&B 项目设置
    WANDB_ENTITY = "YOUR_WANDB_ENTITY" #@param {type:"string"}
    WANDB_PROJECT = "cs312-a1" #@param {type:"string"}
    # 沿用 Colab 的 Torch；安装训练和图表所需的轻量依赖。
    subprocess.run([sys.executable, "-m", "pip", "install", "--quiet",
                    "wandb==0.31.0", "numpy", "matplotlib", "plotly",
                    "requests", "tqdm", "sentencepiece", "huggingface-hub"], check=True)
    from google.colab import userdata
    import wandb
    import torch

    os.environ.update(
        WANDB_API_KEY=userdata.get("WANDB_API_KEY"),
        WANDB_ENTITY=WANDB_ENTITY,
        WANDB_PROJECT=WANDB_PROJECT,
        WANDB_MODE="online",
    )
    wandb.login(key=os.environ["WANDB_API_KEY"])
    print("Python:", sys.version.split()[0], "Torch:", torch.__version__)
    print("W&B 项目:", f"https://wandb.ai/{WANDB_ENTITY}/{WANDB_PROJECT}")
    ''')

    markdown("""
    ## 3. 一次性准备 Drive 数据（建议 CPU runtime）

    首次勾选 `PREPARE_DRIVE_DATA`。下载器校验文件大小和 SHA-256；成功后取消勾选。
    已用旧版 notebook 准备的数据可以继续使用，无需重新下载。
    """)
    code(r'''
    #@title 一次性下载公开数据
    PREPARE_DRIVE_DATA = False #@param {type:"boolean"}
    import hashlib
    import urllib.request

    if PREPARE_DRIVE_DATA:
        if RELEASE_FILE.exists():
            revision = json.loads(RELEASE_FILE.read_text())["revision"]
        elif DATA_REVISION_FILE.exists():
            revision = json.loads(DATA_REVISION_FILE.read_text())["revision"]
        else:
            with urllib.request.urlopen(f"https://huggingface.co/api/datasets/{DATA_REPO}/revision/main") as response:
                revision = json.load(response)["sha"]
            DATA_REVISION_FILE.write_text(json.dumps({"revision": revision}))
        repo = make_snapshot(SOURCE_REPO, LOCAL_ROOT / "snapshots")
        run_module(repo, "download_data", "--output-dir", DRIVE_DATA,
                   "--repo-id", DATA_REPO, "--revision", revision)
        release = {"repo": DATA_REPO, "revision": revision,
                   "manifest_sha256": hashlib.sha256((DRIVE_DATA / "manifest.json").read_bytes()).hexdigest()}
        RELEASE_FILE.write_text(json.dumps(release, indent=2))
        print("数据已就绪:", DRIVE_DATA)
    else:
        print("跳过下载；已有 Drive 数据时继续下一步。")
    ''')

    markdown("""
    ## 4. GPU 与本地训练数据

    切换 GPU 后重跑 1–2，再运行本单元。数据从 Drive 复制到 `/content`，训练从本地磁盘读。
    `PRECISION` 是明确的运行环境设置；若实验研究精度，请在这里选择并记录它。
    训练耗时由实际 GPU 和梯度累积设置决定，不能按 Modal H100 的耗时保证。
    """)
    code(r'''
    #@title GPU 与数据
    PRECISION = "auto" #@param ["auto", "mp", "bf16", "fp32"]
    import shutil

    assert torch.cuda.is_available(), "请先选择 GPU runtime。"
    GPU_NAME = torch.cuda.get_device_name(0)
    if PRECISION == "auto":
        PRECISION = "mp" if torch.cuda.is_bf16_supported(including_emulation=False) else "fp32"
    print("GPU:", GPU_NAME, "精度:", PRECISION)
    release = json.loads(RELEASE_FILE.read_text())
    manifest = json.loads((DRIVE_DATA / "manifest.json").read_text())
    receipt = LOCAL_DATA / "copied_release.json"
    ready = receipt.exists() and json.loads(receipt.read_text()) == release
    ready = ready and all((LOCAL_DATA / entry["path"]).is_file()
                          and (LOCAL_DATA / entry["path"]).stat().st_size == entry["size_bytes"]
                          for entry in manifest["files"])
    if not ready:
        # 完整复制后才写完成标记；复制中断时重跑本单元。
        for entry in manifest["files"]:
            destination = LOCAL_DATA / entry["path"]
            destination.parent.mkdir(parents=True, exist_ok=True)
            print("复制:", entry["path"], flush=True)
            shutil.copyfile(DRIVE_DATA / entry["path"], destination)
        shutil.copyfile(DRIVE_DATA / "manifest.json", LOCAL_DATA / "manifest.json")
        receipt.write_text(json.dumps(release))
    os.environ["DL_ALCHEMY_DATA_REVISION"] = release["revision"]
    print("训练数据:", LOCAL_DATA)
    ''')

    markdown("""
    ## 5. 编辑 `.py`，选择实验

    首次使用 `experiments.a1_basics.pilot`（6,400 条序列），通过后切换到各题模块。
    在 Drive 工作目录中编辑对应 `.py` 的 `RUNS` 并保存，再运行第 6 步预览。
    `RUN_INDICES` 留空时只跑 `RUN_INDEX`；填 `1-11`、`0,2,5` 或 `all` 可依次跑多个。
    范围包含两个端点。批量任务共用启动时的源码快照，每个配置使用独立进程和 W&B run。

    同一组对照保持 `EXPERIMENT_ID`；新一组实验换标识。每次点击训练都会生成新的 run，
    重复相同索引也会重新训练。`MICRO_BATCH_SIZE=0` 自动使用所选 run 的完整 batch size，
    不做梯度累积；设为正数时，它是请求的每次前向序列数上限，实际使用它与有效
    batch size 的最大公约数，以训练时打印值为准。
    有效 batch size 仍来自 `.py`。最终精度和梯度累积配置会显示并记录到 W&B。
    """)
    code(r'''
    #@title 选择脚本和配置
    EXPERIMENT_MODULE = "experiments.a1_basics.pilot" #@param {type:"string"}
    EXPERIMENT_ID = "pilot-v1" #@param {type:"string"}
    # 实验标识使用字母、数字和短横线，也用于 run 名称。
    RUN_INDEX = 0 #@param {type:"integer"}
    # 留空用 RUN_INDEX；例如 "1-11"、"0,2,5"；"all" 跑全部，不自动跳过已完成的 run。
    RUN_INDICES = "" #@param {type:"string"}
    # 0 = 自动使用所选 run 的 batch_size；显存不足时可设为 4、8 等正数。
    MICRO_BATCH_SIZE = 0 #@param {type:"integer"}

    def launch(action, *arguments):
        # 每次启动都从 Drive 复制最新文件，新解释器不会复用旧的 import 缓存。
        archive_dir = SNAPSHOT_DIR if action != "list" else None
        repo = make_snapshot(SOURCE_REPO, LOCAL_ROOT / "snapshots", archive_dir)
        environment = os.environ.copy()
        environment["CS312_SOURCE_SNAPSHOT"] = str(SNAPSHOT_DIR / f"{repo.name}.zip") if archive_dir else ""
        environment["WANDB_NOTES"] = "Source snapshot: " + environment["CS312_SOURCE_SNAPSHOT"]
        print("执行快照:", repo)
        run_module(repo, "colab.a1_runner", action,
                   "--module", EXPERIMENT_MODULE, "--experiment-id", EXPERIMENT_ID,
                   *arguments, env=environment)
    ''')

    markdown("""
    ## 6. 预览脚本中的 RUNS

    修改 `.py` 后运行本单元确认列表，以及当前设置对应的 microbatch 和梯度累积次数。
    它不会启动训练；会先显示待跑索引队列，选择索引仍在第 5 步修改。
    """)
    code('launch("list", "--index", RUN_INDEX, "--indices", RUN_INDICES,\n'
         '       "--micro-batch-size", MICRO_BATCH_SIZE)')

    markdown("""
    ## 7. 在 Colab GPU 上启动选中的实验

    勾选后运行。保持单元格运行，终端会打印 W&B run 链接；训练曲线在网页实时查看。
    每个配置完成后才启动下一个；失败或停止时不再启动后续任务。
    runtime 结束后队列不会在后台继续，也不恢复中断训练。再次启动会创建新 run，
    不自动跳过已完成的索引；例如索引 0 已完成，则填 `1-11` 继续其余配置。
    """)
    code(r'''
    #@title 按顺序训练选中的 runs
    RUN_TRAINING = False #@param {type:"boolean"}
    if RUN_TRAINING:
        launch("train", "--index", RUN_INDEX, "--indices", RUN_INDICES,
               "--model-dir", MODEL_DIR,
               "--precision", PRECISION, "--micro-batch-size", MICRO_BATCH_SIZE)
    else:
        print("预览配置后勾选 RUN_TRAINING，运行本单元。")
    ''')

    markdown("""
    ## 8. 调用该题的 analyze(runs)，上传图表

    从 W&B 读取当前模块、当前 `EXPERIMENT_ID` 下已完成的训练，调用最新 `.py` 的
    `analyze(runs)`，把返回的图表上传到同一项目下的新分析 run。可以反复修改分析函数并重画，
    无需重新训练。所有图表在线查看，本步骤不保存 PNG/CSV 到 Drive。

    各题附带基础图，需按题意继续扩展分析。`runs` 中每条记录包含
    `name`、`id`、`url`、`config`、`summary`、`history`；`history` 按 optimizer step 合并训练和验证指标。
    返回 `{图表名称: 图表对象}`，支持 Matplotlib Figure、W&B Table/图表和 Plotly Figure。
    登录、创建分析 run 和上传由公共入口完成，不写进各题脚本。

    本步骤只需 1–2 和 5 的环境/选择设置，可在 CPU runtime 单独使用。
    """)
    code(r'''
    #@title 分析并上传 W&B
    RUN_ANALYSIS = False #@param {type:"boolean"}
    if RUN_ANALYSIS:
        launch("analyze")
    else:
        print("至少完成一条训练后，勾选 RUN_ANALYSIS。")
    ''')

    notebook = {"cells": cells, "metadata": {"colab": {"name": "A1_Colab.ipynb"},
                "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                "language_info": {"name": "python", "version": "3.12"}}, "nbformat": 4, "nbformat_minor": 5}
    for index, cell in enumerate(cells):
        cell["id"] = f"cs312-a1-{index:02d}"
    text = json.dumps(notebook, ensure_ascii=False, indent=1) + "\n"
    for destination in (ROOT / "A1_Colab.ipynb", ROOT.parent / "colab_notebooks" / "A1_Colab.ipynb"):
        destination.write_text(text, encoding="utf-8")
        print(destination)


if __name__ == "__main__":
    main()
