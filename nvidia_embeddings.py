
import os
import requests
import streamlit as st
from langchain_core.embeddings import Embeddings


class NemotronEmbeddings(Embeddings):

    def __init__(self):
        # First check environment variables
        self.api_key = os.getenv("NVIDIA_API_KEY")

        # If not found, check Streamlit Secrets
        if not self.api_key:
            try:
                self.api_key = st.secrets["NVIDIA_API_KEY"]
            except Exception:
                self.api_key = None

        if not self.api_key:
            raise ValueError("NVIDIA_API_KEY is missing. Check Streamlit Secrets.")

        self.api_key = self.api_key.strip()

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

        if response.status_code == 401:
            raise ValueError(
                "NVIDIA rejected the API key. Check that your NVIDIA_API_KEY "
                "in Streamlit Secrets is valid and active."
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
