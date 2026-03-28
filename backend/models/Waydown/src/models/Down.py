import json
import asyncio
from datetime import datetime
from tqdm.asyncio import tqdm_asyncio as tqdm
import re as RE

import Async_Gpt_chatbot  # 假设这是异步版本的Gpt_chatbot

SYSTEM_MESSAGE = "You are ChatGPT, a large language model trained by OpenAI.\nKnowledge cutoff: 2023-09\nCurrent date: [2024-09-15]"
ASK_MESSAGE = '''In this sentence: "{}", What is the relationship between "{}" and "{}"?
Select the 5 relationship types you think are most likely answer from this list: "{}", sorting them from most likely to least likely.
Your answer should only be a json list containing the keys "relation1" to "relation5", for example: {{"relation1":<first possible type>, "relation2":<second possible type>,……}}'''

async def process_episode(episode, is_pubmed, pid_map, pid_back, chatbot):
    meta_train = episode['meta_train']
    meta_test = episode['meta_test']

    type_list = episode['relation']
    if not is_pubmed:
        type_list = [pid_map[item] for item in type_list]

    tokens = meta_test['tokens']
    h = meta_test['h'][0]
    t = meta_test['t'][0]
    sentence = ' '.join(tokens)

    question = ASK_MESSAGE.format(sentence, h, t, str(type_list))
    try:
        answer = await chatbot.send_single(question)
    except Exception as e:
        print(f"An error occurred: {e}")
        return None

    maybe_relations =[]
    # 使用正则表达式提取花括号内的内容
    match = RE.search(r'\{.*\}', answer)
    if match:
        json_string = match.group(0)
        try:
            parsed_json = json.loads(json_string)
            # 确保 'relation1' 和 'relation2' 都存在于解析后的 JSON 中
            if 'relation1' in parsed_json:
                maybe_relations .append(parsed_json['relation1'])
            if 'relation2' in parsed_json:
                maybe_relations.append(parsed_json['relation2'])

        except json.JSONDecodeError:
            print("Error")
    else:
        print("Error")

    back_map = []
    ret_relations = []
    ret_train = []

    for re in maybe_relations:
        for i, type_item in enumerate(type_list):
            if type_item == re:
                back_map.append(i)
                if not is_pubmed:
                    re = pid_back[re]
                ret_relations.append(re)
                ret_train.append(meta_train[i])
                break

    if not is_pubmed:
        type_list = [pid_back[item] for item in type_list]

    while len(ret_relations) < 2:
        print("random")
        for i, type_item in enumerate(type_list):
            if type_item not in ret_relations:
                back_map.append(i)
                ret_relations.append(type_item)
                ret_train.append(meta_train[i])
                break

    return {
        'meta_test': meta_test,
        'relation': ret_relations,
        'meta_train': ret_train,
        'back_map': back_map
    }

async def down(test_file, is_pubmed):
    output_file = datetime.now().strftime("%m-%d_%H-%M-%S") + '.json'
    result = []

    with open('pid2name.json', 'r') as f:
        data = json.load(f)

    pid_map = {k: v[0] for k, v in data.items()}
    pid_back = {v[0]: k for k, v in data.items()}

    with open(test_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
        data = data[0:1500]

    chatbot = Async_Gpt_chatbot.MyChatBot(SYSTEM_MESSAGE)

    tasks = [process_episode(episode, is_pubmed, pid_map, pid_back, chatbot) for episode in data]
    for result_chunk in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc="Downing: "):
        result.append(await result_chunk)

    with open(output_file, 'a', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False)

if __name__ == '__main__':
    asyncio.run(down('test_pubmed_input-5-1.json', True))
