import torch
from thop import profile, clever_format
from model.PSS2DK1ASPPCA import ParaTransCNN
import os

# 检查 GPU 可用性，并设置设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 初始化模型并移动到 GPU
num_classes = 2  # 请根据实际类别数修改
model = ParaTransCNN(num_classes=num_classes).to(device)

# 生成输入数据，并移动到 GPU
input_tensor = torch.randn(4, 3, 224, 224).to(device)

# 计算 FLOPs 和参数量
flops, params = profile(model, inputs=(input_tensor,))

# 格式化输出
macs, formatted_params = clever_format([flops, params], "%.3f")

# 输出信息
output_text = f"ParaTransCNN 模型的计算量和参数量：\nFLOPs: {macs}\nParams: {formatted_params}\n"
print(output_text)

# 确保保存路径存在
output_path = "checkpoint1/params.txt"
os.makedirs(os.path.dirname(output_path), exist_ok=True)

# 将结果写入文件
with open(output_path, "w") as f:
    f.write(output_text)

print(f"结果已保存到 {output_path}")
