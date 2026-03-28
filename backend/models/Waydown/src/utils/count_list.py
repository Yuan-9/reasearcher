import json
from datetime import datetime

want_change_file=False

answer_file='./data/pred-3-5-1.json'
change_file="01-04_12-28-10_10-5-downone-3-5.json"

with open(answer_file, 'r', encoding='utf-8') as f:
    ans = json.load(f)

for j in range(len(ans)):
    if ans[j]==-1:
        print(j)
        if want_change_file:
            with open(change_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            data1=data[j+1:]
            date=datetime.now().strftime("%m-%d_%H-%M-%S")
            with open(date+"_"+change_file, 'w', encoding='utf-8') as f:
                json.dump(data1, f, ensure_ascii=False)
            with open("count.txt", "a") as file:
                file.write(date + "\n")
                file.write(str(j) + "\n")
        break
print("finish!")