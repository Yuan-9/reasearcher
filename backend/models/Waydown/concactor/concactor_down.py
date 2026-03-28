import json


def merge_json_lists(file1, file2, output_file):
    # 读取第一个文件
    with open(file1, 'r',encoding="utf-8") as f:
        list1 = json.load(f)

    # 读取第二个文件
    with open(file2, 'r',encoding="utf-8") as f:
        list2 = json.load(f)

    # 合并列表
    merged_list = list1 + list2
    print(len(merged_list))

    # 写入到新的文件
    with open(output_file, 'w',encoding="utf-8") as f:
        json.dump(merged_list, f)


# 使用示例
file1 = '../02-06_17-53-17-0.json'
file2 = '../02-06_20-17-08-5000.json'
output_file = '../test_pubmed_input_down3z-5-5=3-5.json'

merge_json_lists(file1, file2, output_file)
