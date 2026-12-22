# TeethPose · 牙颌三维模型姿态摆正

给定一个被任意旋转的牙颌模型，程序从表面采样点云，预测把它转回原始方向所需的旋转，再把这个旋转应用到完整网格上。输入、输出都支持 **OBJ 和 STL**。

这里的“摆正”以每份 Teeth3DS 原始扫描的方向为准。比如将一份下颌模型随机转动 64.42°，网络摆正后，它和原始方向还差 3.77°。这个例子可以按下方步骤复现。

**第一次看项目，建议先读 [任务定义](报告说明/01_任务定义.md) 和 [实验结果](报告说明/05_实验结果.md)。** 想直接试模型，跳到 [摆正自己的模型](#摆正自己的模型)。想看输入、预测和真值的三维对比，跳到 [复现](#复现)。

## 组员阅读路线

[汇报总目录](报告说明/00_汇报索引.md) 按答辩顺序组织。按分工查阅时，可以从下面的问题直接进入对应文件。

| 想弄懂的问题 | 先读哪份说明 | 对照哪些代码或数据 |
|---|---|---|
| 作业要求什么？怎样算摆正？ | [01 任务定义与流程](报告说明/01_任务定义.md) | [单模型推理与网格导出](src/infer.py) |
| 原始模型都是正的，训练标签从哪来？ | [02 采样、归一化、随机旋转](报告说明/02_数据预处理.md) | [网格处理](src/geometry.py) · [生成点云和固定旋转](src/prepare.py) · [数据划分](config/scans.jsonl) |
| PCA 做了什么？为什么输出 6 个数？ | [03 模型设计与旋转回归](报告说明/03_模型设计.md) | [网络结构与旋转矩阵](src/model.py) |
| 如何训练、选权重、验证演示效果？ | [04 验收方法与答辩步骤](报告说明/04_验收方法.md) | [训练和评测](src/experiment.py) · [三维对比页面模板](src/viewer.html) |
| 镜像增强有效吗？哪些模型误差大？ | [05 对照实验与独立测试](报告说明/05_实验结果.md) | [三组验证结果](results/validation_comparison.csv) · [逐次测试记录](results/test/per_trial.csv) |

## 模型怎样学会摆正

1. **准备标准答案。** 从每个原始网格按三角面面积采样 4096 个点，减去点云中心，再缩放到单位球内。训练时只需要点的 XYZ 坐标，牙位 JSON 用于保留原数据标注。
2. **人为出题。** 每轮训练都随机旋转点云。比如绕某轴转了 60°，正确答案就是绕同一轴反向转 60°。实际训练覆盖任意三维旋转。程序知道自己施加的旋转，因此可以直接算出标准答案。
3. **预测方向。** PCA（主成分分析）先估计牙弓的主要方向，建立局部坐标系。PointNet 从中抽取 512 个点，学习局部形状和原始朝向的关系。输出的 6 个数表示两条候选旋转轴，正交化后再用叉乘得到第三条轴。
4. **还原完整网格。** 把网络预测和 PCA 坐标变换合成为一个旋转矩阵，绕采样中心旋转输入网格的全部顶点。导出时保留原始尺寸和三角面连接。打印贴底和支撑优化属于后续工序。

## 实验效果

900 名患者按人划分，同一人的上下颌始终在同一组。训练、验证、测试分别使用 1440、180、180 份扫描。训练用来更新网络，验证用来选择方案和权重，最后才在独立测试集上评分。

| 验证集方案 | 平均角误差 | 误差 ≤10° |
|---|---:|---:|
| PointNet | 8.96° | 67.6% |
| **PCA + PointNet** | **2.28°** | **97.8%** |
| PCA + PointNet + 左右镜像 | 3.41° | 93.9% |

三组各训练 75 轮。按验证集平均误差，最终采用 **PCA + PointNet 第 70 轮权重**。本次左右镜像使验证误差升高，正式模型关闭了该增强。[训练历史](results/history.csv) · [正式权重](results/best.pt)

在独立测试集上，每份扫描用 8 个固定旋转测试，共 **1440 次**。平均角误差从 **125.69° 降至 3.10°**，中位数为 **1.41°**。74.4% 的试次误差在 5° 以内，95.0% 在 10° 以内。180 份扫描中有 9 份至少一次超过 10°，最大误差 19.99°。[完整测试统计](results/test/metrics.json)

![左图为训练过程中验证集角误差的变化，右图为测试集摆正前后的累计误差分布](results/curves.png)

左图越低表示方向越接近真值，虚线标出选中的轮次。右图横轴是允许的误差，纵轴是达到该要求的试次比例。比如横轴取 10°，摆正后的曲线对应 95%。

## 配置运行环境

只阅读文档和实验结果可以直接使用 GitHub。运行程序时，下面以 Windows PowerShell 和 Python 3.10 为例。实验使用 RTX 4060 Laptop 和 PyTorch 2.5.1+cu121，依赖版本见 [requirements.txt](requirements.txt)。

```powershell
git clone https://github.com/Solonzju/TeethPose.git
cd TeethPose
py -3.10 -m venv .venv
$posePython = ".\.venv\Scripts\python.exe"
& $posePython -m pip install -r requirements.txt
& $posePython -c "import torch; print(torch.__version__, torch.cuda.is_available())"
& $posePython -B -m unittest discover -s tests -v
```

最后一条命令检查患者划分、归一化、逆旋转和模型的旋转一致性，应显示 4 项通过。[测试代码](tests/test_pipeline.py)

下文命令都在仓库根目录运行。重新打开 PowerShell 后，先进入 `TeethPose` 并重新执行 `$posePython = ".\.venv\Scripts\python.exe"`。已有环境的组员也可以把这个变量设为自己的 Python 路径。

## 摆正自己的模型

只需仓库里的权重和一个同类牙颌三角网格。将待摆正文件放在仓库根目录，命名为 `input.obj`，运行以下命令。

```powershell
& $posePython -B src\infer.py correct input.obj work\corrected.obj --checkpoint results\best.pt
```

命令会打印预测的 3×3 旋转矩阵，并生成 `work\corrected.obj`。用三维查看器打开即可。处理 STL 时把输入、输出文件名都改成 `.stl`。可在命令末尾加 `--device cpu` 使用 CPU。

自己的输入只有待摆正模型，程序直接给出预测结果。要计算角误差，需要已知原始方向和施加的旋转，下面的演示会自动生成这两项。

## 复现

### 1. 下载数据

打开 [数据集发布页](https://github.com/Solonzju/TeethPose/releases/tag/teeth3ds-v1)，把 6 个 `data_part_*.zip`、`SHA256SUMS.txt` 和 `extract.py` 放在同一文件夹。压缩包约 7.75 GiB，解压另需约 27.2 GiB。可以直接下载，无需 Git LFS。

假设下载目录是 `D:\TeethDownloads`，在仓库根目录运行以下命令。脚本会逐包验算 SHA-256，并根据项目清单整理目录。

```powershell
$repo = $PWD.Path
$pythonExe = (Get-Command $posePython).Source
Push-Location "D:\TeethDownloads" -ErrorAction Stop
try {
    & $pythonExe extract.py $repo
} finally {
    Pop-Location
}
```

解压成功会显示 `Ready` 和 `3600 files`。目录应如下排列，已有对应数据的组员可以从第 2 步开始。

```text
同一个父目录/
├── TeethPose/
│   ├── config/scans.jsonl
│   ├── results/best.pt
│   └── src/
└── dataset/
    ├── data_part_1/
    ├── …
    └── data_part_6/
```

### 2. 先跑一个三维演示

这两条命令使用现成权重。第一条从训练、验证、测试各取 1 份扫描生成独立的小缓存。第二条用其中的测试样本生成三维对比页。

```powershell
& $posePython -B src\prepare.py --limit 1 --workers 1 --cache work\quick\cache
& $posePython -B src\infer.py demo --cache work\quick\cache --scan OJKNS9DO_lower --trial 0 --checkpoint results\best.pt --output work\quick\demo
Start-Process .\work\quick\demo\index.html
```

打开页面后，从左到右依次是 **旋转输入、网络摆正、原始真值**。拖动任意视图可以同步观察三份模型，滚轮缩放。参考结果为 `64.42° → 3.77°`。导出的完整网格在 `work\quick\demo\OJKNS9DO_lower\` 中，分别对应 `01_input.obj`、`02_corrected.obj` 和 `03_reference.obj`。

### 3. 复核完整测试结果

先处理全部 1800 份扫描，再用仓库权重测试。默认缓存写入 `work\cache\raw_truth_v1_full`，可与上一步的小缓存共存。

```powershell
& $posePython -B src\prepare.py --workers 6
& $posePython -B src\experiment.py evaluate --checkpoint results\best.pt --output work\full_test
& $posePython -B src\infer.py demo --checkpoint results\best.pt --output work\full_demo
```

- `work\full_test\metrics.json` 汇总平均误差、中位数、P95 和各阈值的通过比例。
- `work\full_test\per_trial.csv` 记录每次旋转的输入误差和校正误差，可按最后一列降序找出难例。
- `work\full_demo\index.html` 可切换上颌和下颌。演示从网格重新采样，单例误差可能与固定缓存评测略有差异。

### 4. 自己训练

完成第 3 步的全量预处理后，再运行训练。每轮用验证集每份扫描的前 2 个固定旋转选权重。训练结束后，可以用全部 8 个固定验证旋转比较方案。

```powershell
& $posePython -B src\experiment.py train --epochs 75 --output work\run01
& $posePython -B src\experiment.py evaluate --split val --checkpoint work\run01\best.pt --output work\run01_val
& $posePython -B src\experiment.py evaluate --split test --checkpoint work\run01\best.pt --output work\run01_test
```

`work\run01\history.csv` 保存每轮记录，`best.pt` 保存验证集平均误差最低的权重。复现对照组时，给训练命令加 `--frame raw` 可运行纯 PointNet，加 `--mirror 0.5` 可运行左右镜像组。每组使用单独的输出目录。

## 常见问题

| 现象 | 检查方法 |
|---|---|
| 找不到 OBJ | 按 [扫描清单](config/scans.jsonl) 中的 `obj_relative` 从 `dataset` 开始核对。部分分包有两层同名目录，建议用发布页脚本解压。 |
| 找不到 `.npz` 或 `cases.json` | 先运行对应的预处理命令。快速演示的两条命令需要指定相同的 `--cache`。完整评测使用全量缓存。 |
| 训练或演示提示 `FileExistsError` | 将 `--output` 换成新目录名。运行后的查看命令也要使用新路径。 |
| CUDA 检查显示 `False` | 推理会自动选择 CPU。训练前检查 NVIDIA 驱动和当前 Python 环境里的 PyTorch 版本。 |

## 数据来源

数据来自 Achraf Ben-Hamadou 等人的 [Teeth3DS 项目](https://crns-smartvision.github.io/teeth3ds/)，按 [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/) 许可分享。请保留署名，限非商业使用，禁止分发改编数据。
