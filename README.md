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

从 [Teeth3DS 官方项目](https://crns-smartvision.github.io/teeth3ds/) 获取六个数据分包，将其保留原有结构放到项目同级的 `dataset` 目录。可用 `--dataset` 指定其它位置。牙颌网格、缓存和由扫描生成的交互示例留在本地。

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
