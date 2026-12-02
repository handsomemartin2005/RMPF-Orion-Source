from __future__ import annotations
r'''
python ./teamC_aurora/run_teamC_aurora.py --model_path ./teamC_aurora/aurora
python ./teamC_aurora/run_teamC_aurora.py --model_path ./teamC_aurora/aurora --global_batch_size 2 --micro_batch_size 2

$env:AURORA_TARGET_COL="y_total"
$env:AURORA_CLOUD_IMG_DIR="E:/pycharm/Agno_prediction/dataset/cloud_img"
$env:AURORA_REGION_NAME="焦作"
$env:AURORA_DEBUG_NAN="1"
$env:AURORA_FLOW_LOSS_WEIGHT="0"

python ./teamC_aurora/run_teamC_aurora.py --model_path ./teamC_aurora/aurora --global_batch_size 2 --micro_batch_size 2 --dataloader_drop_last
'''
r'''
# 1) 居民

$env:AURORA_FLOW_LOSS_WEIGHT="0"; python ./teamC_aurora/run_teamC_aurora.py --model_path ./teamC_aurora/aurora --target_col y_resident --output_path ./teamC_aurora/outputs/aurora_y_resident --global_batch_size 12 --micro_batch_size 12 --dataloader_num_workers 8 --save_strategy steps --save_steps 500 --dataloader_drop_last


农业
$env:AURORA_FLOW_LOSS_WEIGHT="0"; python ./teamC_aurora/run_teamC_aurora.py --model_path ./teamC_aurora/aurora --target_col y_agri --output_path ./teamC_aurora/outputs/aurora_y_agri --global_batch_size 12 --micro_batch_size 12 --dataloader_num_workers 8 --save_strategy steps --save_steps 500 --dataloader_drop_last

代理工商业
$env:AURORA_FLOW_LOSS_WEIGHT="0"; python ./teamC_aurora/run_teamC_aurora.py --model_path ./teamC_aurora/aurora --target_col y_proxy_industry --output_path ./teamC_aurora/outputs/aurora_y_proxy_industry --global_batch_size 8 --micro_batch_size 8 --dataloader_num_workers 4 --save_strategy steps --save_steps 500 --dataloader_drop_last

$env:AURORA_FLOW_LOSS_WEIGHT="0"; $env:AURORA_MIN_Y_NONNULL="0.25"; python ./teamC_aurora/run_teamC_aurora.py --model_path ./teamC_aurora/aurora --target_col y_proxy_industry --output_path ./teamC_aurora/outputs/aurora_y_agri --global_batch_size 12 --micro_batch_size 12 --dataloader_num_workers 8 --save_strategy steps --save_steps 500 --dataloader_drop_last
$env:AURORA_FLOW_LOSS_WEIGHT="0"; $env:AURORA_MIN_Y_NONNULL="0.25"; python ./teamC_aurora/run_teamC_aurora.py --model_path ./teamC_aurora/aurora --target_col y_proxy_industry --output_path ./teamC_aurora\outputs/aurora_y_proxy_industry --precision fp16 --global_batch_size 4 --micro_batch_size 4 --dataloader_num_workers 4 --save_strategy steps --save_steps 500 --dataloader_drop_last
'''
# -*- coding: utf-8 -*-


import os
import argparse

from runner import AuroraRunner


def main():
    parser = argparse.ArgumentParser("Run TeamC_Aurora (TeamB processed + cloud_img)")

    # --- 必填：数据与云图 ---
    parser.add_argument(
        "--data_path",
        type=str,
        default=r"teamB\outputs\<teamB_run>\processed",
        help="TeamB processed folder (contains master_daily_filled.parquet etc.)",
    )
    parser.add_argument(
        "--cloud_img_dir",
        type=str,
        default=r"dataset\cloud_img",
        help="Cloud image root dir (will be scanned recursively; filename contains YYYYMMDD).",
    )

    # --- 目标列/地区/气象变量筛选 ---
    parser.add_argument(
        "--target_col",
        type=str,
        default="",
        help="Target column in master/y_wide (e.g., y_proxy_industry). Leave empty to auto-pick.",
    )
    parser.add_argument(
        "--region_name",
        type=str,
        default="焦作",
        help="Region name used in generated text prompts.",
    )
    parser.add_argument(
        "--topk_exog",
        type=int,
        default=8,
        help="Top-K exogenous weather variables (by abs corr) used in text.",
    )

    # --- 时序窗口 ---
    parser.add_argument("--seq_len", type=int, default=30, help="History length (days)")
    parser.add_argument("--pred_len", type=int, default=7, help="Forecast length (days)")

    # --- 训练配置（建议先小batch跑通） ---
    parser.add_argument("--mode", type=str, default="pretrain", choices=["pretrain", "fine_tune"])
    parser.add_argument(
        "--model_path",
        type=str,
        default=r".\aurora",
        help="Model path. For pretrain, must contain aurora/config.json; for fine_tune, point to checkpoint dir.",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default=r".\teamC_aurora\outputs\aurora_teamC_jiaozuo",
        help="Output directory for checkpoints/logs.",
    )

    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--min_learning_rate", type=float, default=0.0)
    parser.add_argument("--num_train_epochs", type=float, default=30.0)
    parser.add_argument("--train_steps", type=int, default=0)

    parser.add_argument("--global_batch_size", type=int, default=2)
    parser.add_argument("--micro_batch_size", type=int, default=2)

    parser.add_argument("--precision", choices=["fp32", "fp16", "bf16"], type=str, default="fp32")
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--deepspeed", type=str, default=None)

    parser.add_argument("--save_strategy", choices=["steps", "epoch", "no"], type=str, default="epoch")
    parser.add_argument("--save_steps", type=int, default=None)
    parser.add_argument("--save_total_limit", type=int, default=3)
    parser.add_argument("--save_only_model", action="store_true")

    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--eval_strategy", choices=["steps", "epoch", "no"], type=str, default="no")
    parser.add_argument("--eval_steps", type=int, default=None)

    parser.add_argument("--adam_beta1", type=float, default=0.9)
    parser.add_argument("--adam_beta2", type=float, default=0.95)
    parser.add_argument("--adam_epsilon", type=float, default=1e-8)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument(
        "--lr_scheduler_type",
        choices=["constant", "linear", "cosine", "constant_with_warmup"],
        type=str,
        default="constant",
    )
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--warmup_steps", type=int, default=0)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--dataloader_num_workers", type=int, default=2)

    # ✅ 新增：训练阶段丢掉最后一个不完整 batch，避免 batch_size=1 触发 BN 报错
    parser.add_argument("--dataloader_drop_last", action="store_true")

    parser.add_argument("--seed", type=int, default=5252)

    args = parser.parse_args()

    # ====== 把“项目内真实资源”通过环境变量传给 TeamB_Multimodal_Dataset ======
    os.environ["AURORA_CLOUD_IMG_DIR"] = args.cloud_img_dir
    os.environ["AURORA_REGION_NAME"] = args.region_name
    os.environ["AURORA_TOPK_EXOG"] = str(args.topk_exog)
    if args.target_col.strip():
        os.environ["AURORA_TARGET_COL"] = args.target_col.strip()

    runner = AuroraRunner(
        model_path=args.model_path,
        output_path=args.output_path,
        mode=args.mode,
        seed=args.seed,
    )

    runner.train_model(
        data_path=args.data_path,
        seq_len=args.seq_len,
        pred_len=args.pred_len,

        micro_batch_size=args.micro_batch_size,
        global_batch_size=args.global_batch_size,

        train_steps=args.train_steps,
        num_train_epochs=args.num_train_epochs,

        precision=args.precision,
        eval_strategy=args.eval_strategy,
        eval_steps=args.eval_steps,
        save_strategy=args.save_strategy,
        save_steps=args.save_steps,
        learning_rate=args.learning_rate,
        min_learning_rate=args.min_learning_rate,
        adam_beta1=args.adam_beta1,
        adam_beta2=args.adam_beta2,
        adam_epsilon=args.adam_epsilon,
        lr_scheduler_type=args.lr_scheduler_type,
        warmup_ratio=args.warmup_ratio,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        gradient_checkpointing=args.gradient_checkpointing,
        deepspeed=args.deepspeed,
        logging_steps=args.logging_steps,
        max_grad_norm=args.max_grad_norm,
        dataloader_num_workers=args.dataloader_num_workers,
        save_only_model=args.save_only_model,
        save_total_limit=args.save_total_limit,

        # ✅ 新增：传给 runner
        dataloader_drop_last=args.dataloader_drop_last,
    )


if __name__ == "__main__":
    main()
