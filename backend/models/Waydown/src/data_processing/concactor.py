import os
import json
from datetime import datetime

# 获取当前目录下的所有json文件
json_files = [f for f in os.listdir() if f.endswith('.json')]

# 按照begin_index对文件进行排序
json_files.sort(key=lambda x: int(x.split('-')[-1].split('.')[0]))

# 初始化结果列表
result = []
length=0

# 遍历所有json文件
for json_file in json_files:
    # 打开并加载json文件
    with open(json_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
        length+=len(data)
        # 将数据添加到结果列表中
        result.extend(data)
        print(length)

# 将结果保存到json文件中
with open('10-1-downone-5-1.json', 'w', encoding='utf-8') as f:
    json.dump(result, f, ensure_ascii=False)
