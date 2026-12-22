# TeethPose · 牙颌三维模型姿态摆正

从任意三维旋转的 Teeth3DS 三角网格恢复数据集里的原始方向。模型读取点云 XYZ，输出旋转矩阵。导出的 OBJ 保留原始顶点数量、三角面和物理尺寸。

## 文件入口

| 目录 | 内容 |
|---|---|
| [报告说明](报告说明/00_汇报索引.md) | 任务口径、数据处理、模型设计、运行方法和实验结果 |
| `src/` | 全量预处理、训练、测试、OBJ 摆正和结果展示 |
| `config/` | 从历史清单继承的 1800 个模型与患者划分 |
| `results/` | 正式权重、角度统计和训练曲线 |
| `work/` | 本项目的可重建缓存、日志和试运行文件 |

## 复现

从 [数据集下载页](https://github.com/Solonzju/TeethPose/releases/tag/teeth3ds-v1) 下载 6 个 `data_part_*.zip`、`SHA256SUMS.txt` 和 `extract.py` 到同一文件夹。压缩包共约 7.75 GiB，解压另需约 27.2 GiB。在下载目录执行以下命令，把示例路径换成自己的项目根目录。

```powershell
python extract.py "E:\PrintLab\Final\TeethPose"
```

脚本会校验各包，并按项目清单把 1800 对 OBJ 和 JSON 解压到项目同级的 `dataset` 目录。下载时无需安装 Git LFS。已有对应数据的组员可以直接运行预处理。

数据来自 Achraf Ben-Hamadou 等人的 [Teeth3DS 项目](https://crns-smartvision.github.io/teeth3ds/)，使用 [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/) 许可。请保留署名，限非商业使用，禁止分发改编数据。

在 Windows 上用 Python 3.10 和 `requirements.txt` 安装依赖。本次实验使用 PyTorch 2.5.1+cu121 与 RTX 4060 Laptop。以下命令在仓库根目录运行，`$posePython` 指向装好依赖的 Python。

```powershell
$posePython = 'python'
New-Item -ItemType Directory -Path work\tmp -Force | Out-Null
$env:TEMP = "$PWD\work\tmp"
$env:TMP = $env:TEMP
$env:OMP_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '1'
& $posePython -B -m unittest discover -s tests -v
& $posePython -B src\prepare.py --workers 6
& $posePython -B src\experiment.py train --epochs 75 --output work\tmp\reproduce
& $posePython -B src\experiment.py evaluate --checkpoint work\tmp\reproduce\best.pt --output work\tmp\reproduce_test
& $posePython -B src\infer.py demo --checkpoint work\tmp\reproduce\best.pt --output work\tmp\reproduce_demo
```

摆正单个同类 OBJ 或 STL，输出格式由文件扩展名决定：

```powershell
& $posePython -B src\infer.py correct input.obj corrected.obj --checkpoint results\best.pt
& $posePython -B src\infer.py correct input.stl corrected.stl --checkpoint results\best.pt
```

运行上面的 `demo` 命令后，双击本地生成的 `work\tmp\reproduce_demo\index.html`，可查看离线交互样例并下载 OBJ。也可把 `--checkpoint` 指向随仓库提供的 `results\best.pt`，直接生成演示。
