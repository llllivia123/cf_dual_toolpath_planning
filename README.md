# FDM 碳纤维 3D 打印算法

## 项目概述
本项目专注于 FDM（熔融沉积成型）碳纤维 3D 打印技术，通过 ABAQUS 模拟主应力方向，生成方向性填充路径的 G-code，实现高强度打印件。项目包含多个示例，分别以来不同项目，从基础路径生成到高级切片器集成，且后续需扩展。
1. 0_abaqus / common : 原创基础路径，后续扩展
2. eg1 ：stressfield 路径，依赖https://github.com/jminardi/mecode
3. eg2 ：compas_slicer 路径，依赖https://github.com/compas-dev/compas_slicer 
## 文件夹结构

```
test example/
├── data/                          # 输入数据文件
│   ├── abaqus.csv                 # ABAQUS 原始输出数据
│   ├── ep_1.STEP                  # 3D 模型文件（STEP 格式）
│   ├── layer_paths.csv            # 处理后的层路径数据
│   └── principal_stress_directions_2D.csv  # 主应力方向数据
├── src/                           # 源代码，按项目分类
│   ├── 0_abaqus/                  # 示例 0：ABAQUS 数据处理
│   │   ├── abaqus_test.py         # ABAQUS 数据测试脚本
│   │   └── abaqus_to_gcode_0.py   # 基础 G-code 生成
│   ├── eg1_stressfield/           # 示例 1：应力场 G-code 生成
│   │   └── eg1_stressfield_gcode.py  # 应力场路径生成
│   ├── eg2_compas_slicer/         # 示例 2：COMPAS Slicer 方向性填充
│   │   └── eg2_compas_slicer_directional_infill.py  # 高级切片器集成
│   └── common/                    # 通用工具
│       └── path_generation.py     # 路径生成工具
├── output/                        # 输出结果，按项目分类
│   ├── 0_test_output/             # 示例 0 输出
│   │   └── layer_paths.gcode      # 基础 G-code
│   └── eg2_test_output/           # 示例 2 输出
│       ├── directional_infill.gcode  # 方向性填充 G-code
│       ├── gcode_preview_test.gcode  # 预览测试文件
│       ├── slicer_with_directional_infill.json  # 切片器配置
│       └── README.md               # 示例 2 详细说明
└── README.md                      # 本文件
```

## 文件说明

### 数据文件 (data/)
- **abaqus.csv**：ABAQUS 有限元分析原始输出，包含节点应力数据
- **ep_1.STEP**：3D 打印模型，STEP 格式几何文件
- **layer_paths.csv**：处理后的路径数据，包含每层节点顺序和坐标
- **principal_stress_directions_2D.csv**：主应力方向数据，包含 dx/dy 向量

### 源代码 (src/)
#### 示例 0 (0_abaqus/)
基础示例：从 ABAQUS 数据生成简单 G-code
- `abaqus_test.py`：数据读取和预处理
- `abaqus_to_gcode_0.py`：生成基础 G-code（无方向性优化）

#### 示例 1 (eg1_stressfield/)
应力场示例：基于应力方向生成路径
- `eg1_stressfield_gcode.py`：实现应力场引导的路径规划

#### 示例 2 (eg2_compas_slicer/)
高级示例：集成 COMPAS Slicer 的方向性填充
- `eg2_compas_slicer_directional_infill.py`：使用 mock COMPAS Slicer 生成优化 G-code

#### 通用工具 (common/)
- `path_generation.py`：路径生成和数据处理工具函数

### 输出结果 (output/)
- **0_test_output/**：示例 0 的 G-code 输出
- **eg2_test_output/**：示例 2 的完整输出，包括 G-code、测试文件和配置

## 使用说明

### 环境要求
- Python 3.8+
- 依赖包：numpy, pandas, scipy, matplotlib
- 可选：COMPAS Slicer (用于真实切片)

### 运行示例
1. **示例 0**：
   ```bash
   cd src/0_abaqus
   python abaqus_to_gcode_0.py
   ```
   输出：`output/0_test_output/layer_paths.gcode`

2. **示例 2**：
   ```bash
   cd src/eg2_compas_slicer
   python eg2_compas_slicer_directional_infill.py -m ../data/ep_1.STEP -s ../data/principal_stress_directions_2D.csv -o ../output/eg2_test_output
   ```
   输出：方向性填充 G-code 和测试文件

### G-code 预览
- 使用 VS Code G-code 扩展预览
- 或在线工具如 GCode.ws

## 注意事项
- 当前使用 mock COMPAS Slicer，生产环境建议安装真实库
- G-code 兼容 Marlin/RepRap 固件
- 温度参数需根据碳纤维材料调整
- 路径优化基于贪心算法，可扩展为更高级算法

## 扩展方向
1. 集成真实 COMPAS Slicer
2. 多层路径连续性优化
3. 材料自适应参数
4. 实时预览集成
5. 结合论文复现
   - [Exceptional Mechanical Performance by Spatial Printing with Continuous Fiber: Curved Slicing, Toolpath Generation and Physical Verification]
   - [Stress field-aware infill toolpath generation for additive manufacturing of continuous fiber reinforced polymer composites]
   - [Field-Based Toolpath Generation for 3D Printing Continuous Fibre Reinforced Thermoplastic Composites]


## Repository Convention

This repository follows a strict separation between source code, experiment entry points, configuration files, example inputs, generated outputs, and documentation.

| Directory   | Purpose                                                  | Git policy |
| ----------- | -------------------------------------------------------- | ---------- |
| `src/`      | Core algorithm and evaluation source code                | Tracked    |
| `scripts/`  | Reproducible experiment entry points                     | Tracked    |
| `configs/`  | Machine, matrix, fiber, and travel parameters            | Tracked    |
| `examples/` | Small reproducible input examples                        | Tracked    |
| `output/`   | Generated G-code, metrics, CSV, PNG, and debug artifacts | Ignored    |
| `docs/`     | Reports, notes, references, and selected figures         | Tracked    |
| `tests/`    | Smoke tests and basic unit tests                         | Tracked    |

### Source code

Core algorithms must be placed under src/.

src/common/stress_field/: stress-field processing, scalar field construction, iso-curve extraction, and fiber candidate generation.
src/common/fiber_planning/: fiber selection, ordering, regions, travel management, and future fiber optimization.
src/common/matrix_planning/: matrix shell, hole shell, raster generation, transition band, support refinement, and G-code writing.
src/evaluation/: matrix, fiber, dual-channel, support, travel, and geometry evaluation.

src/ should not contain generated G-code, PNG, CSV, JSON, temporary scripts, or third-party source trees.

### Experiment scripts

All runnable experiment entry points should be placed under scripts/.

### Typical examples:

scripts/run_full_pipeline.py
scripts/run_matrix.py
scripts/run_fiber.py
scripts/run_support_check.py
scripts/run_fiber_budget_sweep.py

scripts/ should call functions from src/, not duplicate algorithm logic.

### Generated outputs

All generated results should be written to output/.

### Recommended run structure:

| Path                                         | Content                             |
| -------------------------------------------- | ----------------------------------- |
| `output/run_YYYY_MM_DD_HHMM/matrix/`         | matrix G-code, preview, and metrics |
| `output/run_YYYY_MM_DD_HHMM/fiber/`          | fiber G-code, preview, and metrics  |
| `output/run_YYYY_MM_DD_HHMM/support/`        | support samples and support preview |
| `output/run_YYYY_MM_DD_HHMM/combined/`       | combined matrix + fiber preview     |
| `output/run_YYYY_MM_DD_HHMM/metrics.json`    | aggregated run metrics              |
| `output/run_YYYY_MM_DD_HHMM/run_config.json` | saved run configuration             |


Files in output/ are generated artifacts and should not be committed to Git.

### Documentation

Project documents should be placed under docs/.

docs/reports/weekly/: weekly reports.
docs/reports/milestones/: milestone reports, final summaries, and summer plans.
docs/notes/: development notes and algorithm ideas.
docs/references/: paper notes and third-party code reading notes.
docs/assets/: selected figures used in README or reports.

Large batches of generated figures should remain in output/, not in docs/assets/.

### Third-party references

Third-party slicer or path-planning codebases, such as CuraEngine, OrcaSlicer, PrusaSlicer, and NEPath-AM-CNC, should not be copied into this repository.

They should only be documented in:

external_references.md
docs/references/

Only self-maintained implementation code should be placed in src/.