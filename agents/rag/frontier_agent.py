import os
import re
from typing import Dict, List, Optional

import litellm
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

load_dotenv(override=True)

# LiteLLM reads GROQ_API_KEY and OPENROUTER_API_KEY from the environment.
GROQ_MODEL = "groq/openai/gpt-oss-120b"
OPENROUTER_MODEL = "openrouter/nvidia/nemotron-3.5-super-vl:free"


def _complete(messages: List[Dict[str, str]], model: str, key_name: str, retries: int = 3, **kwargs) -> str:
    """Shared LiteLLM call: checks the API key and retries when the reply comes back empty."""
    if not os.getenv(key_name):
        raise EnvironmentError(f"{key_name} is not set in .env")

    for _ in range(retries):
        response = litellm.completion(model=model, messages=messages, **kwargs)
        # Some providers (e.g. free OpenRouter reasoning models) can return empty content
        content = response.choices[0].message.content
        if content and content.strip():
            return content
    raise RuntimeError(
        f"{model} returned an empty reply {retries} times in a row "
        f"(finish_reason={response.choices[0].finish_reason}). Try again or pass a different model."
    )


def call_groq(messages: List[Dict[str, str]], model: Optional[str] = None, **kwargs) -> str:
    """Sends chat messages to Groq through LiteLLM and returns the reply text."""
    return _complete(messages, model or GROQ_MODEL, "GROQ_API_KEY", **kwargs)


def call_openrouter(messages: List[Dict[str, str]], model: Optional[str] = None, **kwargs) -> str:
    """Sends chat messages to OpenRouter through LiteLLM and returns the reply text."""
    return _complete(messages, model or OPENROUTER_MODEL, "OPENROUTER_API_KEY", **kwargs)


PROVIDERS = {
    "groq": (call_groq, GROQ_MODEL),
    "openrouter": (call_openrouter, OPENROUTER_MODEL),
}


class FrontierAgent:
    name = "Frontier Agent"

    def __init__(
        self,
        collection,
        provider: str = "groq",
        model: Optional[str] = None,
        encoder_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ):
        """
        Set up this instance by choosing the LLM provider (Groq or OpenRouter via LiteLLM),
        connecting to the Chroma collection, and loading the vector encoding model
        """
        self.log("Initializing Frontier Agent")
        if provider not in PROVIDERS:
            raise ValueError(f"Unknown provider '{provider}'. Choose from {list(PROVIDERS)}.")
        self.provider = provider
        self._call, default_model = PROVIDERS[provider]
        self.model = model or default_model
        self.log(f"Frontier Agent is setting up with {self.provider} ({self.model})")
        self.collection = collection
        self.encoder = SentenceTransformer(encoder_name)
        self.log("Frontier Agent is ready")

    def log(self, message: str):
        print(f"[{self.name}] {message}")

    def make_context(self, similars: List[str], prices: List[float]) -> str:
        """
        Create context that can be inserted into the prompt
        :param similars: similar products to the one being estimated
        :param prices: prices of the similar products
        :return: text to insert in the prompt that provides context
        """
        message = "To provide some context, here are some other items that might be similar to the item you need to estimate.\n\n"
        for similar, price in zip(similars, prices):
            message += f"Potentially related product:\n{similar}\nPrice is ${price:.2f}\n\n"
        return message

    def messages_for(
        self, description: str, similars: List[str], prices: List[float]
    ) -> List[Dict[str, str]]:
        """
        Create the message list to be included in the LLM call
        :param description: a description of the product
        :param similars: similar products to this one
        :param prices: prices of similar products
        :return: the list of messages in the chat format
        """
        message = f"Estimate the price of this product. Respond with the price, no explanation\n\n{description}\n\n"
        message += self.make_context(similars, prices)
        return [{"role": "user", "content": message}]

    def find_similars(self, description: str, n_results: int = 5):
        """
        Return documents and prices of items similar to the description by looking in the Chroma datastore
        """
        self.log(f"Frontier Agent is performing a RAG search of the Chroma datastore to find {n_results} similar products")
        vector = self.encoder.encode([description])
        results = self.collection.query(query_embeddings=vector.astype(float).tolist(), n_results=n_results)
        documents = results["documents"][0][:]
        prices = [m["price"] for m in results["metadatas"][0][:]]
        self.log("Frontier Agent has found similar products")
        return documents, prices

    def get_price(self, s: str) -> float:
        """
        A utility that plucks a floating point number out of a string
        """
        s = s.replace("$", "").replace(",", "")
        match = re.search(r"[-+]?\d*\.\d+|\d+", s)
        return float(match.group()) if match else 0.0

    def price(self, description: str) -> float:
        """
        Make a call to the LLM to estimate the price of the described product,
        by looking up 5 similar products and including them in the prompt to give context
        :param description: a description of the product
        :return: an estimate of the price
        """
        self.log(f"Frontier Agent is estimating: {description[:100]!r}")
        documents, prices = self.find_similars(description)
        self.log(f"Frontier Agent is about to call {self.model} with context including {len(documents)} similar products")
        reply = self._call(
            self.messages_for(description, documents, prices),
            model=self.model,
            seed=42,
            max_tokens=1000,
        )
        result = self.get_price(reply)
        self.log(f"Frontier Agent completed - predicting ${result:.2f}")
        return result
