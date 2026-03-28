import json
from sklearn.metrics import precision_score, recall_score, f1_score


def read_json_file(file_path):
    """读取JSON文件并返回数据"""
    with open(file_path, 'r') as file:
        data = json.load(file)
    return data


def calculate_metrics(answer_list, predict_list, average='micro'):
    """计算并返回P, Recall, F1值，使用微观平均"""
    p = precision_score(answer_list, predict_list, average=average)
    recall = recall_score(answer_list, predict_list, average=average)
    f1 = f1_score(answer_list, predict_list, average=average)
    return p, recall, f1


if __name__ == "__main__":
    # 读取数据
    answer_list = read_json_file('./K4examples1000-04-26_11-41-16answer.json')
    predict_list = read_json_file('../data/pred-2-4.json')

    # 计算P, Recall, F1
    p, recall, f1 = calculate_metrics(answer_list, predict_list[0:1000], average='micro')

    # 打印结果
    print(f"P (Precision, Micro): {p}")
    print(f"Recall (Micro): {recall}")
    print(f"F1 Score (Micro): {f1}")
