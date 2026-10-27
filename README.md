# 环糊精–多酚 Vina 对接分数预测模型

本仓库使用小样本机器学习，根据多酚的分子结构和原 α、β、γ 环糊精类型，预测相应组合的 Vina 对接分数，并辅助候选排序。

训练数据包含 32 种多酚与三类原环糊精的 96 组聚合对接评分。模型输入包括分子描述符、形式电荷和 2048 位 Morgan 指纹；预测器采用带正则化的指纹核回归。按多酚留出和按骨架留出的嵌套验证 MAE 分别为 0.154364 和 0.249339 kcal/mol。

## 目录

- `models/`：训练好的模型和说明。
- `data/`：训练特征、历史对接分数、示例和结构。
- `src/`：特征校验、模型训练和预测逻辑。
- `webapp/`：SDF 文件输入、特征生成和预测界面。
- `results/`：历史验证结果和示例预测。
- `train.py`、`screen.py`、`predict.py`：训练、筛选与结果导出入口。

## 网页预测（Windows）

安装 64 位 Python 3.12 后，双击 `install_web.bat` 安装依赖，再双击 `start_web.bat`。在浏览器选择多酚 SDF 文件，生成特征、运行预测并下载结果。详细说明见 [网页使用说明](webapp/usage_zh.txt)。

## 命令行

```bash
python -m pip install -r requirements.txt
python run.py
python predict.py
```

`run.py` 复现模型选择与训练流程；`predict.py` 导出历史验证结果。依赖、示例输入及其他命令见各目录说明。
