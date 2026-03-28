import os
import openai
from tenacity import retry, stop_after_attempt, wait_random_exponential

# Load the API key from an environment variable
OpenAI_API = os.getenv("OPENAI_API_KEY")

PROXY_URL = "http://localhost:7890"

MODEL = "gpt-3.5-turbo"
# MODEL="gpt-4"

debug_information = False
USE_PROXY = True


class MyChatBot:
    chat_history = []

    def __init__(self, system_message):
        openai.api_key = OpenAI_API[0]
        #openai.api_base = "https://gpt-proxy-doa.pages.dev/v1"
        if USE_PROXY:
            openai.proxy = PROXY_URL
        self.api_key_list = OpenAI_API
        self.api_key_index = 0
        self.chat_history.append({"role": "system", "content": system_message})
        self.response = None
        self.system_message = system_message

    # 为请求添加指数回退，使用tenacity.retry装饰器。以下使用tenacity.wait_random_exponential函数向请求添加随机指数回退。
    @retry(wait=wait_random_exponential(min=1, max=120), stop=stop_after_attempt(10))
    def completion_with_backoff(self, **kwargs):
        return openai.ChatCompletion.create(**kwargs)

    # 将completion_with_backoff函数应用于send方法，send将能够自动处理速率限制，同时遵循指数退避策略。在遇到openai速率限制时更稳定地运行程序。
    def send(self, question):
        if debug_information:
            print("=========User 's prompt=========")
            print(question)
        self.chat_history.append({"role": "user", "content": question})

        response = self.completion_with_backoff(
            model=MODEL,
            messages=self.chat_history,
            temperature=0.1
        )
        ret = response['choices'][0]['message']['content']

        if debug_information:
            print("=====OpenAI API 's response=====")
            print(ret)
        return ret

    def chat(self, message):
        if debug_information:
            print("=========User 's prompt=========")
            print(message[-1]['content'])
        response = self.completion_with_backoff(
            model=MODEL,
            messages=message,
            temperature=0.1
        )

        ret = response['choices'][0]['message']['content']

        if debug_information:
            print("=====OpenAI API 's response=====")
            print(ret)
        return ret

    def start_new_chat(self):
        self.chat_history = []
        self.chat_history.append({"role": "system", "content": self.system_message})
        self.api_key_index = (self.api_key_index + 1) % len(self.api_key_list)
        openai.api_key = self.api_key_list[self.api_key_index]

    def send_single(self, question):
        self.start_new_chat()
        response = self.send(question)
        return response

    def send_single4(self, question):
        if debug_information:
            print("=========User 's prompt=========")
            print(question)
        self.chat_history.append({"role": "user", "content": question})

        response = self.completion_with_backoff(
            model="gpt-4",
            messages=self.chat_history,
            temperature=0.1
        )
        ret = response['choices'][0]['message']['content']

        if debug_information:
            print("=====OpenAI API 's response=====")
            print(ret)
        return ret

    # 将completion_with_backoff函数应用于send方法，send将能够自动处理速率限制，同时遵循指数退避策略。在遇到openai速率限制时更稳定地运行程序。
    def send_not_safe(self, question):

        if debug_information:
            print("=========User 's prompt=========")
            print(question)
        self.chat_history = []
        self.chat_history.append({"role": "system", "content": self.system_message})
        self.chat_history.append({"role": "user", "content": question})

        response = openai.ChatCompletion.create(
            model=MODEL,
            messages=self.chat_history,
            temperature=0.1
        )
        ret = response['choices'][0]['message']['content']

        if debug_information:
            print("=====OpenAI API 's response=====")
            print(ret)
        return ret


def main():
    system_message = "You are a helpful assistant."
    my_chat_bot = MyChatBot(system_message)

    question = """你好，请问你能告诉我Python中如何计算两个数的和吗？"""
    response = my_chat_bot.send_single(question)
    print("AI回复:", response)


if __name__ == '__main__':
    main()
