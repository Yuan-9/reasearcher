# -*- coding: utf-8 -*-
import os
import httpx

from tenacity import retry, wait_random_exponential, stop_after_attempt
from openai import AsyncOpenAI
from tqdm import tqdm
import asyncio


# Load the API key from an environment variable
OpenAI_API = os.getenv("OPENAI_API_KEY")

PROXY_URL = "http://localhost:7890"

MODEL = "gpt-3.5-turbo"
# MODEL="gpt-4-turbo-preview"


debug_information = False
USE_PROXY = True


class MyChatBot:
    chat_history = []

    def __init__(self, system_message):
        if USE_PROXY:
            self.client = AsyncOpenAI(
                http_client=httpx.AsyncClient(proxies=PROXY_URL),
                api_key=OpenAI_API[0]
            )
        else:
            self.client = AsyncOpenAI(
                base_url="https://gpt-proxy-doa.pages.dev/v1",
                api_key=OpenAI_API[0]
            )
        self.api_key_list = OpenAI_API
        self.api_key_index = 0
        self.chat_history.append({"role": "system", "content": system_message})
        self.response = None
        self.system_message = system_message

    @retry(wait=wait_random_exponential(min=1, max=120), stop=stop_after_attempt(10))
    async def completion_with_backoff(self, **kwargs):
        return await self.client.chat.completions.create(**kwargs)

    async def send(self, question):
        if debug_information:
            print("=========User 's prompt=========")
            print(question)
        self.chat_history.append({"role": "user", "content": question})

        response = await self.completion_with_backoff(
            model=MODEL,
            messages=self.chat_history,
            temperature=0.1
        )
        ret = response.choices[0].message.content

        if debug_information:
            print("=====OpenAI API 's response=====")
            print(ret)
        return ret

    async def send_not_safe(self, question):

        if debug_information:
            print("=========User 's prompt=========")
            print(question)
        self.chat_history = []
        self.chat_history.append({"role": "system", "content": self.system_message})
        self.chat_history.append({"role": "user", "content": question})

        response = await self.client.chat.completions.create(
            model=MODEL,
            messages=self.chat_history,
            temperature=0.1
        )
        ret = response.choices[0].message.content

        if debug_information:
            print("=====OpenAI API 's response=====")
            print(ret)
        return ret

    async def start_new_chat(self):
        self.chat_history = []
        self.chat_history.append({"role": "system", "content": self.system_message})
        self.api_key_index = (self.api_key_index + 1) % len(self.api_key_list)

    async def send_single(self, question):
        await self.start_new_chat()
        response = await self.send(question)
        return response

progress = 0
pbar = tqdm(total=5)

async def send_and_process(bot, question, i):
    global progress
    response = await bot.send_not_safe(question)
    processed_response = f"Task {i}: " + response
    progress += 1

    return processed_response

async def update_progress():
    global progress
    while progress < 5:
        pbar.update(progress - pbar.n)
        await asyncio.sleep(0.1)
    pbar.update(progress - pbar.n)

async def main():
    bot = MyChatBot("Hello, I'm an AI assistant.")
    tasks = []
    for i in range(5):
        tasks.append(send_and_process(bot, """背景知识（实体类型定义）：
'建筑': 包括机场、医院、旅馆、图书馆、餐馆、体育设施、剧院等的名称。
给定句子为："此上
国立清华大学校长办公处

 钱学森谨上（航空机架门）
十五日

◎……注文
①钱学森1934年从交通大学机械系铁道工程专业毕业后，同年考取清华大学第二届庚子赔款留美公费生，学习航空专业。赴美前，清华大学特意安排他去杭州飞机制造厂、南昌第二航空修理厂等数家工厂参观学习。这封信及随后的七封信，均为钱学森实习和赴美前及在美期间与清华大学联系的信件。
"
根据给定的句子，请识别出其中类型是"建筑"的实体。
如果不存在则回答：无
按照表格形式回复，表格有两列且表头为|实体类型|实体名称|:""",i))
    progress_task = asyncio.create_task(update_progress())
    responses = await asyncio.gather(*tasks)
    await progress_task
    for i, response in enumerate(responses):
        print(i, response)

if __name__ == '__main__':

    asyncio.run(main())


