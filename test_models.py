#!/usr/bin/env python3
"""
测试脚本：验证添加的回归模型功能
"""

import numpy as np
import torch
from argument import parse_opt 
from experiment import run_kcn

def test_models():
    """测试所有模型的功能"""
    print("开始测试模型功能...")
    
    # 解析参数
    args = parse_opt()
    
    # 设置随机种子
    np.random.seed(args.random_seed)
    torch.manual_seed(args.random_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.random_seed)
        torch.cuda.manual_seed_all(args.random_seed)
    
    print(f"使用设备: {args.device}")
    print(f"数据集: {args.dataset}")
    print(f"训练文件: {args.train_file}")
    print(f"预测文件: {args.Spatial_data_to_be_predicted}")
    print(f"输出文件: {args.Spatial_data_predicted}")
    
    try:
        # 运行实验
        run_kcn(args)
        print("\n✅ 所有模型测试完成！")
        
    except Exception as e:
        print(f"\n❌ 测试过程中出现错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_models()
