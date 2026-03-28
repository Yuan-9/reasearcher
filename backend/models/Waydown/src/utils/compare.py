import json

with open('output_file.json', 'r',encoding='utf-8') as f:
    answer_data = json.load(f)

with open('pred-5-1.json', 'r',encoding='utf-8') as f:
    pred_data = json.load(f)

answer_list = []
for i in answer_data:
    answer_list.append(i['answer'])

num = 0
correct = 0
for k in range(len(answer_data)):
    if answer_list[k] == pred_data[k]:
        correct += 1
    num += 1
print(correct/num*100,"%")
