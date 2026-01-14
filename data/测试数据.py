import numpy as np
import glob
from sklearn.model_selection import train_test_split

# 设置随机数种子，确保划分固定
RANDOM_SEED = 123

# 文件夹路径（只用一个文件夹）
data_path = r'D:\国专材料\基本信息\属性融合\训练数据'
all_file_list = glob.glob(fr'{data_path}\*.txt')

# --------------------
# 1. 提取公共坐标
# --------------------
coordinates_set = None
third_columns_dict = {}

for file in all_file_list:
    data = np.loadtxt(file, delimiter=' ', usecols=(0, 1, 2))
    coordinates = set(tuple(row[:2]) for row in data)  # 提取坐标并转换为集合

    if coordinates_set is None:
        coordinates_set = coordinates
    else:
        coordinates_set &= coordinates  # 取交集

    # 保存每个文件的第三列数据
    third_columns_dict[file] = {tuple(row[:2]): row[2] for row in data}

# --------------------
# 2. 合并所有文件的公共坐标行
# --------------------
merged_data = []
for coord in coordinates_set:
    row = [coord[0], coord[1]]  # 前两列是坐标
    for file in all_file_list:
        row.append(third_columns_dict[file].get(coord, np.nan))
    merged_data.append(row)

merged_data = np.array(merged_data)

# --------------------
# 3. 构建 X 和 y
# --------------------
X = np.hstack((merged_data[:, :2], merged_data[:, 3:]))  # 坐标 + 其余特征
y = merged_data[:, 2]  # 第一个文件的第三列作为 y（可根据需求改）

# --------------------
# 4. 归一化（对特征部分）
# --------------------
cols_to_normalize = X[:, 2:]  # 从第三列到最后一列
min_vals = np.min(cols_to_normalize, axis=0)
max_vals = np.max(cols_to_normalize, axis=0)
normalized_cols = (cols_to_normalize - min_vals) / (max_vals - min_vals + 1e-12)
X[:, 2:] = normalized_cols

# --------------------
# 5. 划分训练集和测试集
# --------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_SEED
)

# --------------------
# 6. 保存为 npz 文件
# --------------------
out_path = fr'{data_path}\data.npz'
np.savez(out_path, Xtrain=X_train, Ytrain=y_train, Xtest=X_test, Ytest=y_test)

print("X_train:", X_train.shape)
print("X_test:", X_test.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)
print(f"合并完成，结果已保存到 {out_path}")
