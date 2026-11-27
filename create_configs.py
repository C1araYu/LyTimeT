#!/usr/bin/env python3
"""
创建所有8阶动力学系统的配置文件
"""

import os
from pathlib import Path
import yaml

def create_config(dataset_name, seed=1, epochs=1000):
    """创建配置文件"""
    config = {
        'lr': 0.001,
        'seed': seed,
        'if_cuda': True,
        'gamma': 0.5,
        'log_dir': '../logs',
        'train_batch': 8,
        'val_batch': 1,
        'test_batch': 1,
        'num_workers': 8,
        'model_name': 'vit-tide',
        'data_filepath': '../data',
        'dataset': dataset_name,
        'context_frames': 2,
        'prediction_horizon': 8,
        'max_frames': 16,
        'clip_stride': 1,
        'gradient_clip': 1.0,
        'forecast_skip_policy': 'fixed_last_observed',
        'ranking_method': 'greedy_forward',
        'image_size': [128, 128],
        'patch_size': 16,
        'latent_dim': 64,
        'depth': 6,
        'heads': 8,
        'lr_schedule': [20, 50, 100, 300, 600],
        'lambda_pred': 1.0,
        'lambda_lyap': 0.0,
        'target_file': 'states.npy',
        'num_gpus': 1,  # 使用1个GPU
        'epochs': epochs
    }
    return config

def create_configs_for_dataset(dataset_name):
    """为指定数据集创建配置文件"""
    print(f"\n=== Creating configs for {dataset_name} ===")
    
    # 创建配置目录
    config_dir = str(Path(__file__).resolve().parent / "configs" / dataset_name / "vit")
    os.makedirs(config_dir, exist_ok=True)
    
    # 为不同的seeds创建配置文件
    for seed in [1, 2, 3]:
        config = create_config(dataset_name, seed=seed)
        config_file = os.path.join(config_dir, f"config{seed}.yaml")
        
        with open(config_file, "x") as f:
            yaml.dump(config, f, default_flow_style=False, sort_keys=False)
        
        print(f"Created: {config_file}")

def main():
    # 8阶动力学系统列表
    datasets = [
        "coupled_oscillators",  # 4个耦合谐振子
        "lorenz_4d",           # 耦合Lorenz系统
        "rossler_lorenz"       # Rossler-Lorenz耦合系统
    ]
    
    for dataset in datasets:
        create_configs_for_dataset(dataset)
    
    print("\n=== All configs created successfully! ===")

if __name__ == "__main__":
    main()
