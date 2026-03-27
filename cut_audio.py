import os
from pydub import AudioSegment

# 设定音频文件路径
audio_folder = "/home/likai/ssd3/dnr-separation/audios"  # 替换为你的音频文件夹路径
output_folder = "/home/likai/ssd3/dnr-separation/audios-sg"  # 替换为输出文件保存的路径

# 剪切片段的时间间隔（以毫秒为单位）
segment_duration = 10000  # 设定每段的长度为1秒（1000毫秒）
start = 20000
# 确保输出文件夹存在
if not os.path.exists(output_folder):
    os.makedirs(output_folder)

# 遍历路径下的所有子文件夹和文件
for root, dirs, files in os.walk(audio_folder):
    for filename in files:
        if filename.endswith(".wav"):  # 确保只处理 .wav 文件
            file_path = os.path.join(root, filename)
            audio = AudioSegment.from_wav(file_path)
            
            # 获取音频时长（毫秒）
            audio_length = len(audio)
            end = min(start + segment_duration, audio_length)
            
            # 提取音频片段
            segment = audio[start:end]
            
            # 生成新的文件名，格式为 原文件名_start_end.wav
            output_filename = f"{os.path.splitext(filename)[0]}_{start}_{end}.wav"
            
            # 保持相对路径结构
            relative_path = os.path.relpath(root, audio_folder)
            output_dir = os.path.join(output_folder, relative_path)
            
            # 确保输出的子文件夹存在
            if not os.path.exists(output_dir):
                os.makedirs(output_dir)
            
            output_filepath = os.path.join(output_dir, output_filename)
            
            # 保存剪切的片段
            segment.export(output_filepath, format="wav")
            print(f"Saved: {output_filepath}")