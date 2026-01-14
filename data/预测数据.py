from typing import final

import numpy as np
import glob

xiaoceng = "6_2"

file_list = glob.glob(fr'D:\国专材料\基本信息\属性融合/*.txt')

# 新增代码：Hilbert曲线排序（替换原来的np.random.shuffle）
from hilbertcurve.hilbertcurve import HilbertCurve




# 数据加载和处理流程
# -----------------------------------------------------------
# 用字典来存储所有文件的坐标
coordinates_set = None
third_columns_dict = {}

for file in file_list:
    data = np.loadtxt(file, delimiter=' ', usecols=(0, 1, 2))
    coordinates = set(tuple(row[:2]) for row in data)

    if coordinates_set is None:
        coordinates_set = coordinates
    else:
        coordinates_set &= coordinates

    third_columns_dict[file] = {tuple(row[:2]): row[2] for row in data}

# 合并数据
merged_data = []
for coord in coordinates_set:
    row = [coord[0], coord[1]]
    for file in file_list:
        row.append(third_columns_dict[file].get(coord, np.nan))
    merged_data.append(row)

merged_data = np.array(merged_data)

# 数据抽稀
merged_data_sparse = merged_data[::1]
merged_data_sparse = merged_data_sparse[merged_data_sparse[:, 0].argsort()]
final_sparse_data = merged_data_sparse[::1]

# 坐标处理
coords = final_sparse_data[:, :2].astype(float)
x_min, x_max = coords[:, 0].min(), coords[:, 0].max()
y_min, y_max = coords[:, 1].min(), coords[:, 1].max()

coords_norm = np.zeros_like(coords)
coords_norm[:, 0] = (coords[:, 0] - x_min) / (x_max - x_min)
coords_norm[:, 1] = (coords[:, 1] - y_min) / (y_max - y_min)

# 关键修复点2：使用正确的维度参数2
n_bits = 16
coords_int = (coords_norm * (2 ** n_bits - 1)).astype(int)
hilbert_curve = HilbertCurve(n_bits, 2)  # 16-bit精度，2维

# 计算Hilbert距离
hilbert_distances = hilbert_curve.distances_from_points(coords_int.tolist())  # 批量计算
sorted_indices = np.argsort(hilbert_distances)
# final_sparse_data = final_sparse_data[sorted_indices]

# 应用混合排序
# final_sparse_data = hybrid_sort(final_sparse_data, 20)
np.random.seed(10)
np.random.shuffle(final_sparse_data)
np.random.seed(11)
np.random.shuffle(final_sparse_data)
np.random.seed(12)
np.random.shuffle(final_sparse_data)
np.random.seed(2)
np.random.shuffle(final_sparse_data)
np.random.seed(1)
np.random.shuffle(final_sparse_data)

# 数据标准化
X = final_sparse_data
cols_to_normalize = X[:, 2:]
min_vals = np.nanmin(cols_to_normalize, axis=0)
max_vals = np.nanmax(cols_to_normalize, axis=0)
normalized_cols = (cols_to_normalize - min_vals) / (max_vals - min_vals + 1e-8)
X[:, 2:] = normalized_cols

# 保存数据
np.savez(fr'D:\国专材料\基本信息\属性融合\训练数据\predicting_data.npz', X=X)
