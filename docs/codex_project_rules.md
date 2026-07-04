# Codex Project Rules

你正在维护的项目是：

cf_dual_toolpath_planning

这是一个面向双通道连续碳纤维 FDM 3D 打印路径规划的研究型 Python 项目。

请始终遵守以下工程约定。

1. 目录职责

src/ 只存放核心算法源码和评价逻辑。
scripts/ 只存放运行入口和实验脚本。
configs/ 存放参数配置。
examples/ 存放最小可复现输入数据。
output/ 存放所有运行结果，不进入 Git。
docs/ 存放文档、报告、笔记和精选图片。
tests/ 存放 smoke tests 和基础单元测试。
第三方源码不进入主仓库，只在 external_references.md 或 docs/references/ 中记录。

2. 新增代码放置规则

stress-field 方向场、scalar field、iso-curve、fiber candidate 相关逻辑放入：

src/common/stress_field/

fiber selection、fiber ordering、fiber regions、fiber travel management、fiber optimizer 相关逻辑放入：

src/common/fiber_planning/

matrix shell、hole shell、raster、transition band、support-aware refinement、matrix writer 相关逻辑放入：

src/common/matrix_planning/

matrix / fiber / dual-channel / support / travel / geometry evaluation 相关逻辑放入：

src/evaluation/

实验运行入口放入：

scripts/

不要把实验入口直接写进 src/ 模块中。

3. 输出结果规则

所有运行生成的文件必须输出到 output/ 下的 run folder，例如：

output/run_YYYY_MM_DD_HHMM/

一个 run folder 推荐包含：

matrix/
fiber/
support/
combined/
metrics.json
run_config.json
run_log.txt

不要把 G-code、PNG、CSV、JSON metrics 写入 src/、examples/ 或 docs/。

精选图片如果需要用于 README 或汇报，可以手动复制到 docs/assets/，但默认生成图片仍应写入 output/。

4. Git 规则

不要提交：

output/
大型数据文件
完整第三方源码
__pycache__/
*.pyc
临时 copy 文件
自动生成的 G-code / PNG / CSV / JSON

可以提交：

src/
scripts/
configs/
examples/data/ 中的小型示例输入
docs/ 中的正式文档
tests/
.gitignore
README.md

5. 修改代码规则

修改前先说明要改哪些文件。
不要一次性重构多个层。
不要无理由改变算法逻辑。
不要改变已有输出文件名、metrics 字段、JSON 字段，除非用户明确要求。
不要删除 legacy 文件；如果需要保留历史版本，应移动到 archive/ 并写 README 说明。
每次修改后至少运行：

python -m py_compile src/common/stress_field/*.py src/common/fiber_planning/*.py src/common/matrix_planning/*.py src/evaluation/*.py

如涉及运行流程，还应运行对应 scripts/ 或 smoke test。

6. 当前研究主线

当前项目已有两条基础路径：

matrix path：boundary-aware ordered hybrid matrix path
fiber path：stress-field selected fiber reinforcement path

下一阶段主要新增：

src/common/fiber_planning/fiber_subset_optimizer.py
src/common/matrix_planning/matrix_transition_band.py
src/common/matrix_planning/matrix_support_refinement.py
scripts/run_fiber_budget_sweep.py
scripts/run_full_pipeline.py

所有 optimized path 的输出应进入 output/run_xxx/，并通过现有 evaluation 模块检验。