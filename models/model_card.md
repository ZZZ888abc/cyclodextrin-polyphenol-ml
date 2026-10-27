# 模型说明

模型为 FingerprintKernelRegressor（alpha=1.0），输入多酚描述符、电荷、Morgan 指纹和原 α、β、γ 环糊精类型，输出预测 Vina 分数（kcal/mol）。训练数据为 32 种多酚对应的 96 组对接评分。多酚留出与骨架留出的嵌套验证结果分别为 MAE 0.154364 和 0.249339 kcal/mol。
