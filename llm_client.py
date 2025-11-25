# llm_client.py

import os
import time
import requests


class LLMClient:
    def __init__(self, model_name: str):
        """
        model_name: "deepseek" 或 "ernie"
        """
        self.name = model_name.lower()

        if self.name == "deepseek":
            self.api_key = os.getenv("DEEPSEEK_API_KEY")
            self.url = "https://api.deepseek.com/chat/completions"
            self.model = "deepseek-chat"  # 免费可用

        elif self.name == "ernie":
            self.api_key = os.getenv("QIANFAN_ACCESS_KEY")  # 你已有的 token
            self.url = "https://qianfan.baidubce.com/v2/chat/completions"
            self.model = os.getenv("ERNIE_MODEL", "ernie-4.5-turbo-128k")

        else:
            raise ValueError(f"未知模型: {model_name}")

        if not self.api_key:
            raise Exception(f"{self.name} 的 API KEY 没有在 .env 中设置")

    def ask(self, prompt: str, retry: int = 3) -> str:
        """
        统一接口：输入 prompt，返回模型的纯文本字符串
        """

        for _ in range(retry):
            try:
                headers = {"Content-Type": "application/json"}

                # DeepSeek
                if self.name == "deepseek":
                    headers["Authorization"] = f"Bearer {self.api_key}"
                    payload = {
                        "model": self.model,
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": 0.1
                    }

                    r = requests.post(self.url, json=payload, headers=headers, timeout=40)
                    r.raise_for_status()
                    data = r.json()
                    return data["choices"][0]["message"]["content"]

                # ERNIE 千帆（RETROFIT token）
                elif self.name == "ernie":
                    headers["Authorization"] = f"Bearer {self.api_key}"

                    payload = {
                        "model": self.model,
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": 0.01
                    }

                    r = requests.post(self.url, json=payload, headers=headers, timeout=40)
                    r.raise_for_status()
                    data = r.json()
                    return data["choices"][0]["message"]["content"]

            except Exception as e:
                print(f"[ERROR] {self.name} 调用失败: {e}")
                time.sleep(1.5)

        # 如果最终还是失败
        return "[]"
