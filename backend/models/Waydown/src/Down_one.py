import asyncio
import json
import sys
from datetime import datetime
from tqdm import tqdm
import re

import Async_Gpt_chatbot
import Async_Ollama_chatbot

progress = 0
tqdm_len = 5
pbar = tqdm(total=5)
SYSTEM_MESSAGE = "You are ChatGPT, a large language model trained by OpenAI.\nKnowledge cutoff: 2021-09\nCurrent date: [2023-09-15]"
ASK_MESSAGE = '''In this sentence: "{}", What is the relationship between "{}" and "{}"?
Select the relationship type you think is most likely from this list: "{}".
Your answer should only be a json list containing the key "relation", for example: {{"relation":<first possible type>}}\n'''
ANSWER_MESSAGE = """{{"relation":{}}}\n"""
M = 2
is_zero = True
parallel_num=10


async def update_progress():
    global progress, tqdm_len
    while progress < tqdm_len:
        pbar.update(progress - pbar.n)
        await asyncio.sleep(0.1)
    pbar.update(progress - pbar.n)


async def Down_one_sentence(chatbot, episode, pid_map, pid_back, is_pubmed, sem):
    async with sem:
        global progress
        meta_train = episode['meta_train']
        meta_test = episode['meta_test']

        type_list = episode['relation']
        if not is_pubmed:
            type_list = [pid_map[item] for item in type_list]

        type_list_origin = []
        for item in type_list:
            type_list_origin.append(item)

        # print(type_list)

        maybe_relations = []
        back_map = []
        ret_relations = []
        ret_train = []

        for i in range(M):
            question = ""
            k = 1
            if not is_zero:
                for j in range(len(type_list)):
                    for instance in meta_train[j]:
                        tokens = instance['tokens']
                        h = instance['h'][0]
                        t = instance['t'][0]
                        sentence = ' '.join(tokens)

                        question += f"{k}:\n"
                        question += ASK_MESSAGE.format(sentence, h, t, str(type_list))
                        question += ANSWER_MESSAGE.format(type_list[j])
                        k += 1
                question += f"{k}:\n"
            tokens = meta_test['tokens']
            h = meta_test['h'][0]
            t = meta_test['t'][0]
            sentence = ' '.join(tokens)
            question += ASK_MESSAGE.format(sentence, h, t, str(type_list))

            try:
                answer = await chatbot.send_single(question)
            except Exception as e:
                print(f"An error occurred: {e}")
                # Save the results to a JSON file
                # Exit the program
                continue

            # print(type_list[type_num] + " : " + answer)

            # Extract the part within the curly braces
            match = re.search(r'\{.*\}', answer)
            if match:
                json_string = match.group(0)
                try:
                    parsed_json = json.loads(json_string)
                    if 'relation' not in parsed_json:
                        continue
                    maybe_relations.append(parsed_json['relation'])
                except json.JSONDecodeError:
                    continue
            else:
                continue

            for i in range(len(type_list_origin)):
                if parsed_json['relation'] in type_list and type_list_origin[i] == parsed_json['relation']:
                    back_map.append(i)
                    type_list.remove(parsed_json['relation'])
                    if not is_pubmed:
                        parsed_json['relation'] = pid_back[parsed_json['relation']]
                    ret_relations.append(parsed_json['relation'])
                    ret_train.append(meta_train[i])
                    break

        if not is_pubmed:
            type_list_origin = [pid_back[item] for item in type_list_origin]

        is_random = False
        while len(ret_relations) < M:
            is_random = True
            for i in range(len(type_list_origin)):
                if type_list_origin[i] not in ret_relations:
                    back_map.append(i)
                    ret_relations.append(type_list_origin[i])
                    ret_train.append(meta_train[i])
                    break
        if is_random:
            print("Random")

        ret = {
            'meta_test': meta_test,
            'relation': ret_relations,
            'meta_train': ret_train,
            'back_map': back_map
        }
        progress += 1
        return ret


async def Down(test_file, is_pubmed):
    global tqdm_len, pbar
    # chatbot = Async_Gpt_chatbot.MyChatBot(SYSTEM_MESSAGE)
    chatbot = Async_Ollama_chatbot.MyChatBot(SYSTEM_MESSAGE)
    begin_index = 0
    end_index = 1000
    output_file = datetime.now().strftime("%m-%d_%H-%M-%S-") + str(begin_index) + '.json'
    result = []

    # 打开并读取json文件
    with open('pid2name.json', 'r') as f:
        data = json.load(f)

    # 生成新的字典
    pid_map = {k: v[0] for k, v in data.items()}
    pid_back = {v[0]: k for k, v in data.items()}

    # 打开并读取json文件
    with open(test_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    data_index = -1
    sem = asyncio.Semaphore(parallel_num)
    # 对每个episode进行处理
    tasks = []
    for episode in data:
        data_index += 1
        if data_index > end_index or data_index < begin_index:
            continue

        tasks.append(Down_one_sentence(chatbot, episode, pid_map, pid_back, is_pubmed, sem))

    tqdm_len = end_index - begin_index
    pbar = tqdm(total=tqdm_len)
    progress_task = asyncio.create_task(update_progress())
    results = await asyncio.gather(*tasks)
    await progress_task

    # 将结果添加到字典中
    for ret in results:
        result.append(ret)
    # 将结果保存到json文件中
    with open(output_file, 'a', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False)


if __name__ == '__main__':
    asyncio.run(Down('test_pubmed_input_down-10-1=10-1.json', True))
