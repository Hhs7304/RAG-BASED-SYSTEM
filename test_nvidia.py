import os
import requests
from dotenv import load_dotenv

def main():
    load_dotenv()

    url = "https://integrate.api.nvidia.com/v1/chat/completions"

    headers = {
        "Authorization": f"Bearer {os.getenv('LLM_API_KEY')}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": "thinkingmachines/inkling-2-small",
        "messages": [
            {
                "role": "user",
                "content": "What is 7 plus 5?"
            }
        ],
        "temperature": 0.2,
        "top_p": 1,
        "max_tokens": 1024,
        "stream": False
    }

    response = requests.post(
        url,
        headers=headers,
        json=payload,
        timeout=120
    )

    response.raise_for_status()

    print(response.json()["choices"][0]["message"]["content"])

if __name__ == "__main__":
    main()
