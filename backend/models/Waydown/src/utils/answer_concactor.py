import json

with open("./data/pred-3-5.json", 'r', encoding='utf-8') as f:
    ans = json.load(f)
with open("./data/pred-3-5-1.json", 'r', encoding='utf-8') as f:
    ans1 = json.load(f)

flag=False
j=0
for i in range(len(ans)):
    if ans[i]==-1 and not flag:
        flag=True
        print(i)
    if flag:
        ans[i]=ans1[j]
        j+=1
with open("./data/pred-3-5-100.json", 'w', encoding='utf-8') as f:
    json.dump(ans, f, ensure_ascii=False)