import os
from typing import Optional

from backend.models.Chatbots. openai_chatbot import OpenAIChatBot


class ZhiPuChatBot(OpenAIChatBot):

    def __init__(self,
                 system_message: str = "You are a helpful assistant.",
                 api_key: Optional[str] = None,
                 model: str = "glm-4-flash",
                 proxy_url: Optional[str] = None,
                 base_url: Optional[str] = "https://open.bigmodel.cn/api/paas/v4/",
):

        # 调用父类的初始化方法，将参数传进去
        super().__init__(
            system_message=system_message,
            api_key=api_key or os.environ.get("ZHIPU_API_KEY"),
            model=model,
            proxy_url=proxy_url,
            base_url=base_url
        )

