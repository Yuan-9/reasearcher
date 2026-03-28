import json

# 读取JSON文件到列表的函数
def read_json_to_list(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)

# 保存列表到JSON文件的函数
def save_list_to_json(data, filepath):
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f)

# 读取数据
llmproto = read_json_to_list('./data/pred-2-1.json')
hcrp = read_json_to_list('./data/pred-5-1.json')
gpt1 = read_json_to_list('./data/1.json')
gpt2 = read_json_to_list('./data/2.json')
origin=read_json_to_list('test_pubmed_input_down4z-5-1=5-1.json')

# 确保读取的列表长度一致
assert len(llmproto) == len(gpt1) == len(gpt2) == 10000, "List lengths are not equal."

# 初始化maybe列表
maybe = [-1] * 10000

k=0

# 遍历列表，更新maybe列表的值
for i in range(10000):
    if llmproto[i] != gpt1[i] and llmproto[i] != hcrp[i]:
        k+=1
        maybe[i] = llmproto[i]
    if i==321:
        print(origin[i])
        print(gpt1[i])
        print(hcrp[i])
    if i==332:
        print(origin[i])
        print(gpt1[i])
        print(hcrp[i])
# 将maybe列表保存到JSON文件
save_list_to_json(maybe, './data/maybe.json')
print(k)
