import os
import numpy as np
import torch
from TransformerDA import TransformerMatcherWithTraining
from ospa_distance import evaluate_ospa_on_dataset


def main():
    """执行OSPA距离评估"""
    # 设置路径
    test_data_path = 'dense_crossing_datasets/dense_crossing_test.npz'
    model_path = 'models/final_model.pt'
    output_dir = 'results/ospa_evaluation'

    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)

    # 配置
    config = {
        'history_len': 4,
        'state_dim': 4,
        'max_measurements': 20,
        'max_tracks': 5,
        'device': 'cuda' if torch.cuda.is_available() else 'cpu'
    }

    print("\nOSPA距离评估：")
    print(f"测试数据: {test_data_path}")
    print(f"模型: {model_path}")
    print(f"输出目录: {output_dir}")
    print(f"设备: {config['device']}")

    # 检查文件是否存在
    if not os.path.exists(test_data_path):
        print(f"错误: 测试数据文件未找到: {test_data_path}")
        return

    if not os.path.exists(model_path):
        print(f"错误: 模型文件未找到: {model_path}")
        return

    # 加载预训练模型
    matcher = TransformerMatcherWithTraining(
        state_dim=config['state_dim'],
        history_len=config['history_len'],
        d_model=64,
        nhead=4,
        num_layers=2,
        dropout=0.1,
        max_measurements=config['max_measurements'],
        max_tracks=config['max_tracks'],
        device=config['device']
    )
    matcher.load_model(model_path)

    # 运行OSPA评估
    try:
        print("\n开始OSPA评估...")
        results = evaluate_ospa_on_dataset(
            matcher=matcher,
            test_data_path=test_data_path,
            output_dir=output_dir,
            history_len=config['history_len'],
            state_dim=config['state_dim'],
            max_measurements=config['max_measurements'],
            max_tracks=config['max_tracks'],
            device=config['device'],
            num_scenarios=40,  # 评估全部40个场景
            c=100.0,  # OSPA截断参数
            p=1  # OSPA阶数参数
        )


        print("\nOSPA评估完成!")
        print(f"结果保存在 {output_dir}")

        # 打印平均指标
        print("\n平均指标:")
        print(f"平均OSPA距离: {results['avg_metrics']['overall_avg_ospa']:.4f}")
        print(f"平均定位误差: {results['avg_metrics']['overall_avg_loc_error']:.4f}")
        print(f"平均基数误差: {results['avg_metrics']['overall_avg_card_error']:.4f}")

    except Exception as e:
        print(f"评估过程中出错: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()