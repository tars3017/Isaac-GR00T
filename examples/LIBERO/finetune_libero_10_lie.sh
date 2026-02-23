set -x -e

# LIBERO-10 (long-horizon) fine-tuning with SE(3) Lie group score matching.

export NUM_GPUS=8

torchrun --nproc_per_node=$NUM_GPUS --master_port=29500 \
    gr00t/experiment/launch_finetune.py \
    --base_model_path nvidia/GR00T-N1.6-3B \
    --dataset_path examples/LIBERO/libero_10_no_noops_1.0.0_lerobot/ \
    --embodiment_tag LIBERO_PANDA \
    --num_gpus $NUM_GPUS \
    --output_dir /tmp/libero_10_lie \
    --save_steps 1000 \
    --save_total_limit 5 \
    --max_steps 100000 \
    --warmup_ratio 0.05 \
    --weight_decay 1e-5 \
    --learning_rate 1e-4 \
    --use_wandb \
    --global_batch_size 640 \
    --color_jitter_params brightness 0.3 contrast 0.4 saturation 0.5 hue 0.08 \
    --dataloader_num_workers 4 \
    --state_dropout_prob 0.8 \
    --use_lie_group_rotation \
    --lie_rot_end 6 \
    --lie_rot_loss_weight 1.0 \
    --lie_num_langevin_steps 100
