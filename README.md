# RMPF-Orion

RMPF-Orion 是面向代理购电业务的日负荷预测框架。它用目标行业的历史负荷作为时序主干，把气象统计、事件文本和气象云图作为上下文，并根据历史窗口偏离参考趋势的程度调整训练样本的贡献。默认用过去 **30 天**预测未来 **7 天**，预测对象是农业（`y_agri`）、居民（`y_resident`）和代理工商业（`y_proxy_industry`）。三个场景使用相同的模型结构，分别训练和加载各自的模型。

## 方法与架构

~~~mermaid
flowchart LR
    Load["目标行业历史负荷"] --> Window["按日期构造滑动窗口"]
    Window --> TCRG["TCRG · 趋势拟合、异常评分、窗口赋权"]
    TCRG -. "启用时加权训练损失" .-> Loss["重构与预测损失"]
    Window --> TS["RevIN + 分块嵌入"]
    Weather["气象统计与可选事件描述"] --> BERT["BERT 文本编码"]
    Cloud["逐日气象云图"] --> ViT["ViT 视觉编码"]
    TS --> Fusion["时序引导的跨模态融合"]
    BERT --> Fusion
    ViT --> Fusion
    Fusion --> Proto["可学习的周期与趋势原型"]
    Fusion --> Decoder["因果时序解码器"]
    Proto --> Flow["Flow 匹配与采样"]
    Decoder --> Head["线性点预测"]
    Decoder --> Flow
    Flow --> Loss
    Head --> Loss
    Flow --> Output
    Head --> Output["预测序列与滚动单步结果"]
~~~

**TCRG（代码中称为 RobustTSF）**对标准化负荷通道拟合二阶趋势，用观测与趋势之间的绝对偏差计算窗口分数。位置评分可突出窗口尾部。默认软权重在分数超过阈值后按阈值与分数之比衰减。训练读取 `window_scores_and_weights.csv`，设置 `AURORA_WEIGHTED_LOSS=1` 后，模型对各样本的重构 MSE 和预测 MSE 加权。位置权重消融用独立历史窗口拟合参考趋势，只用训练窗口校准阈值。

**PMCF-Net（代码中实现为 Aurora）**通过 RevIN 和分块嵌入构造时序 token。文本用 BERT 编码，云图用 ViT 编码，再用时序 token 作查询对齐两类模态。原型检索器按预测位置给可学习的周期与趋势原型分配权重。融合后的时序表示进入因果解码器，检索到的原型用于 Flow 分支。模型提供线性点预测和 Flow 采样两条输出路径。

**入口行为**取决于实验协议。标准训练数据集把筛选出的气象变量、日期和窗口权重组织成结构化文本。推理入口还可读取 TeamD 生成的事件文本，并在缺少对应记录时生成气象文本。新建模型时，BERT 和 ViT 从包内配置初始化并冻结。三行业常规推理脚本走模型默认的采样路径，位置权重消融关闭 Flow 损失，并用线性头评估。论文还描述了输出残差修正，当前预测入口可定位到原型解码、线性头和 Flow 采样，论文所述独立残差映射未在随包源码中定位到。

## 目录导航

| 位置 | 职责 |
| --- | --- |
| [teamA/](teamA/) | 可选的数据目录同步。使用前在 `teamA/config.yaml` 填写数据源地址。 |
| [teamB/](teamB/) | 读取电量和气象工作簿，按天聚合，诊断并处理缺失与异常，生成负荷、气象和窗口权重表。 |
| [teamB/tools/robusttsf.py](teamB/tools/robusttsf.py)、[src/trendfilter_modify/](src/trendfilter_modify/) | TCRG 的窗口异常分数、软权重和趋势滤波求解。 |
| [teamD/](teamD/) | 从新闻文本抽取天气、政策和社会事件，生成按日期和地区索引的预测上下文。 |
| [teamC_aurora/utils/pretrain_dataset.py](teamC_aurora/utils/pretrain_dataset.py) | 选择单行业目标，构造训练窗口、结构化文本、云图输入和可选样本权重。 |
| [teamC_aurora/aurora/modality_connector.py](teamC_aurora/aurora/modality_connector.py) | BERT、ViT、模态特征投影和时序引导的对齐。 |
| [teamC_aurora/aurora/prototype_retriever.py](teamC_aurora/aurora/prototype_retriever.py) | 初始化并检索可学习的周期与趋势原型。 |
| [teamC_aurora/aurora/modeling_aurora.py](teamC_aurora/aurora/modeling_aurora.py) | 时序分块、归一化、跨模态解码、预测头和训练损失。 |
| [teamC_aurora/](teamC_aurora/) | `run_teamC_aurora.py` 发起训练，`runner.py` 与 `trainer/hf_trainer.py` 管理训练和检查点，`predict_teamC_aurora.py` 负责滚动和未来预测。 |
| [ABLATION/](ABLATION/) | 对比鲁棒上下文开关和时序、文本、云图的不同组合。 |
| [weight_ablation/](weight_ablation/) | 固定时间划分，比较无权重、均匀、尾部 7 天、尾部指数与线性五种位置权重。 |
| [experiment_revision/](experiment_revision/) | 运行基线、对齐回测日期、计算 MAE/RMSE/MAPE，生成极端负荷统计并核对论文表格。 |
| [FOR_PAPER/](FOR_PAPER/)、[tests/](tests/) | 绘图、SHAP 分析和现有实验测试。部分验证读取原始实验产物。 |

## 准备环境和数据

从解压后的 `RMPF-Orion_Source` 目录运行。原实验使用 Python 3.13。训练时安装与本机 GPU 兼容的 PyTorch 和 torchvision。

~~~powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
~~~

ZIP 提供代码、模型配置、分词器和历史基线汇总表。训练、预测和论文复算需要另行放入相应的数据、检查点和实验产物。

| 输入 | 预期位置或格式 |
| --- | --- |
| 日电量与气象工作簿 | 在 `teamB/teamB.yaml` 配置 Excel 路径、地区和工作表名称。若使用已有的日级数据，可直接从 TeamC 开始。 |
| 日级处理产物 | `processed/` 中的 `y_wide_filled.parquet` 至少含 `date` 和目标列，`weather_daily.parquet` 含按日对齐的气象字段。鲁棒训练需要 `window_scores_and_weights.csv` 中的 `label_start` 与 `weight`。 |
| 云图 | 云图目录中的图像文件名包含 `YYYYMMDD`。 |
| 事件文本 | 可选的 `window_text.csv` 包含 `date`、`region`、`text`，可由 TeamD 生成。 |
| 推理检查点 | 在 `--outputs_root` 下按 `aurora_y_agri/`、`aurora_y_resident/` 和 `aurora_y_proxy_industry/` 存放对应的模型配置及权重，也可使用目录里的 `checkpoint-*/`。 |

如需从 Excel 构建日级数据，按本地数据调整 `teamB/teamB.yaml`，然后执行以下命令。只做数据处理时，可将 `report.use_llm_agent` 设为 `false`。

~~~powershell
$env:PYTHONPATH = "$PWD;$PWD/src"
python teamB/run_teamB.py
~~~

如有原始新闻文本，可更新 `teamD/configs/teamD_news.yaml`，设置配置所选服务商的 API 密钥，然后运行 `python -m teamD.run_teamD_news --config teamD/configs/teamD_news.yaml`。默认服务商使用 `OPENAI_API_KEY`。

## 训练与预测

以下以农业为例。先把 `$processed` 改成实际的处理产物目录。这里训练和标准预测均保留 Flow 分支的默认配置。配置好权重表后，可在训练前用 `$env:AURORA_WEIGHTED_LOSS = "1"` 启用按样本加权。

~~~powershell
$processed = "teamB/outputs/your_run/processed"
$cloud = "dataset/cloud_img"
$models = "teamC_aurora/outputs"

python teamC_aurora/run_teamC_aurora.py `
  --data_path $processed --cloud_img_dir $cloud `
  --model_path teamC_aurora/aurora --target_col y_agri `
  --output_path "$models/aurora_y_agri" --dataloader_drop_last

python teamC_aurora/predict_teamC_aurora.py `
  --processed_dir $processed --cloud_img_dir $cloud `
  --outputs_root $models `
  --window_text_csv teamD/outputs/aurora_inputs/text_desc/window_text.csv `
  --y_agri
~~~

推理可用 `--y_resident`、`--y_proxy_industry` 或 `--all` 选择场景。输出目录通常为 `teamC_aurora/outputs/prediction/<目标>/pred_<时间>/`，其中 `forecast_future.csv` 保存未来多步预测，`fit_1step.csv` 保存滚动单步预测。`--use_robust` 会读取窗口权重以构造鲁棒上下文。独立的 `--weighted_metrics` 控制加权指标。

## 消融与评估

- **鲁棒和模态消融**按 `ABLATION/run_unified_aurora_ablation.py` 顶部的路径布置数据和检查点。可用 `python ABLATION/run_unified_aurora_ablation.py --experiment all --targets all --dry_run` 查看任务，再去掉 `--dry_run` 执行。
- **位置权重消融**将 `RMPF_PROCESSED_DIR` 指向同时提供 `y_wide.parquet` 和 `weather_daily.parquet` 的目录。可用 `AURORA_CLOUD_IMG_DIR` 指定云图。依次运行 `python weight_ablation/run.py prepare`、`python weight_ablation/run.py run` 和 `python weight_ablation/analyze_results.py weight_ablation/results`。正式设计包含五种策略、三个行业、三个种子，共 45 次训练。使用 `--max-batches` 只做流程检查。
- **论文评估**补齐 [experiment_revision/config.py](experiment_revision/config.py) 所列的原始单步预测、模态消融结果和模型元数据。如素材位于另一根目录，设置 `AGNO_PREDICTION_ROOT`。运行 `python -m experiment_revision.run_pipeline` 生成尾部回测指标、日期交集和溯源表。历史滚动单步与尾部回测的日期范围和分母各自独立，引用指标时请保留对应口径。

