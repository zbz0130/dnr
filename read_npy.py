import numpy as np

data = np.load('Process/Processed_MUSIC_ALL_DATA.npy', allow_pickle=True)

print(f"数据类型: {type(data)}")
print(f"数组形状: {data.shape}")
print(f"元素类型: {data.dtype}")
print(f"总条目数: {len(data)}")
print()
print("前5条路径:")
for i, path in enumerate(data[:5]):
    print(f"  [{i}] {path}")
print()
print("后5条路径:")
for i, path in enumerate(data[-5:]):
    print(f"  [{len(data) - 5 + i}] {path}")
