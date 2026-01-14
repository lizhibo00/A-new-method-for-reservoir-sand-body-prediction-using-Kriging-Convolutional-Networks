import numpy as np
import matplotlib.pyplot as plt

# 启用 LaTeX 文本渲染（需要系统安装 LaTeX）
plt.rcParams.update({
    "text.usetex": True,          # 使用 LaTeX 渲染文本
    "font.family": "serif",       # 使用衬线字体
    "font.serif": ["Times New Roman"],  # 具体字体（可选）
    "axes.labelsize": 24,  # 坐标轴标签大小
})

# 定义高斯核函数
def gaussian_kernel(delta_s, phi):
    """
    计算高斯核函数值
    参数:
    delta_s: 距离标量或数组
    phi: 长度尺度参数
    返回:
    A: 核函数值
    """
    return np.exp(-0.5 * (delta_s / phi) ** 2)

# 设置距离范围
delta_s = np.linspace(0, 10000, 500)  # 从 0 到 10000 的 500 个点

# 设置不同的 phi 值进行比较
phi_values = [500, 1000, 2000, 3000, 4000]

# 创建图形
plt.figure(figsize=(10, 6))

# 计算并绘制不同 phi 值下的曲线
for phi in phi_values:
    A = gaussian_kernel(delta_s, phi)
    plt.plot(delta_s, A, label=f'$\phi = {phi}$', linewidth=2)

# 添加标注和美化图形
plt.xlabel(r'Distance $\Delta s = \|s_j - s_k\|_2$', fontsize=20)
plt.ylabel(r'Adjacency $A_{jk}$', fontsize=20)
plt.title(r'Gaussian Kernel: $A = \exp\left(-\frac{\Delta s^2}{2\phi^2}\right)$', fontsize=22)
plt.legend(fontsize=15)
plt.grid(True, alpha=0.3)
plt.axhline(y=0, color='k', linestyle='-', alpha=0.1)
plt.axhline(y=1, color='k', linestyle='--', alpha=0.3, label='$A = 1$')
plt.tick_params(axis='both', which='major', labelsize=18)
# 添加特殊点的标注
plt.axvline(x=0, color='grey', linestyle=':', alpha=0.5)

# 显示图形
plt.tight_layout()
plt.show()
