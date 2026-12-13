import os
import requests
from langchain_core.embeddings import Embeddings


class NemotronEmbeddings(Embeddings):

    def __init__(self):
        self.api_key = os.getenv("NVIDIA_API_KEY")
        self.url = "https://integrate.api.nvidia.com/v1/embeddings"
        self.model = "nvidia/nemotron-3.5-embed-1b"

    def _embed(self, texts, input_type):

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }

        payload = {
            "input": texts,
            "model": self.model,
            "input_type": input_type,
            "encoding_format": "float",
            "truncate": "END"
        }

        response = requests.post(
            self.url,
            headers=headers,
            json=payload,
            timeout=120
        )

        response.raise_for_status()

        result = response.json()

        return [
            item["embedding"]
            for item in sorted(
                result["data"],
                key=lambda x: x["index"]
            )
        ]

    def embed_documents(self, texts):
        return self._embed(texts, "passage")

    def embed_query(self, text):
        return self._embed([text], "query")[0]