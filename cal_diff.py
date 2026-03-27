import re
import pandas as pd

# 定义提取 avg_sisdr 的正则表达式模式
sisdr_pattern = re.compile(r'avg_sdr:\s*tensor\(\[([-\d.]+)\]')

# 读取并提取两个日志文件中的 avg_sisdr
def extract_sisdr_from_log(log_file):
    sisdr_list = []
    with open(log_file, 'r') as f:
        for line in f:
            match = sisdr_pattern.search(line)
            if match:
                sisdr_list.append(float(match.group(1)))
    return sisdr_list

# 提取日志文件中的 avg_sisdr 值
log1 = '/home/likai/ssd3/dnr-separation/tiger_tt.log'  # 替换为第一个日志文件的路径
log2 = '/home/likai/ssd3/dnr-separation/bsrnn_tt.log'  # 替换为第二个日志文件的路径

sisdr_log1 = extract_sisdr_from_log(log1)
sisdr_log2 = extract_sisdr_from_log(log2)

# 确保两个日志文件提取出的 sisdr 数量相同
assert len(sisdr_log1) == len(sisdr_log2), "两个日志文件的条目数量不同，请检查文件。"

# 计算每个条目的 sisdr 差距
sisdr_diff = [-a + b for a, b in zip(sisdr_log1, sisdr_log2)]

# 将数据转换为 DataFrame
df = pd.DataFrame({
    'index': range(len(sisdr_diff)),
    'sisdr_diff': sisdr_diff,
    'sisdr_log1': sisdr_log1,
    'sisdr_log2': sisdr_log2
})

# 按差距排序，并取出差距最大的20个
top_20_diff = df.sort_values(by='sisdr_diff', ascending=False)

# save to csv
df.to_csv('sisdr_diff.csv', index=False)

# 输出差距最大的20个条目
print(top_20_diff[['index', 'sisdr_diff', 'sisdr_log1', 'sisdr_log2']])