import json
import logging
import os
import sys
from typing import List, Optional

import chromadb
import numpy as np
from dotenv import load_dotenv
from sklearn.manifold import TSNE

from agents.deal_finder.deals import Opportunity
from agents.planner_agent.planning_agent import PlanningAgent

load_dotenv(override=True)

BG_BLUE = "\033[44m"
WHITE = "\033[37m"
RESET = "\033[0m"

# Colors for the 3D plot (same categories as the vector store)
CATEGORIES = [
    "Appliances",
    "Automotive",
    "Cell_Phones_and_Accessories",
    "Electronics",
    "Musical_Instruments",
    "Office_Products",
    "Tools_and_Home_Improvement",
    "Toys_and_Games",
]
COLORS = ["red", "blue", "brown", "orange", "yellow", "green", "purple", "cyan"]


def init_logging():
    root = logging.getLogger()
    root.setLevel(logging.INFO)

    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(logging.INFO)
    formatter = logging.Formatter(
        "[%(asctime)s] [Agents] [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S %z",
    )
    handler.setFormatter(formatter)
    root.addHandler(handler)


class DealAgentFramework:
    """Owns the vector store, the persisted memory of past opportunities, and the PlanningAgent."""

    DB = "products_vectorstore"
    COLLECTION = "products"
    MEMORY_FILENAME = "memory.json"

    def __init__(self, provider: str = "openrouter"):
        init_logging()
        self.provider = provider
        client = chromadb.PersistentClient(path=self.DB)
        self.collection = client.get_or_create_collection(self.COLLECTION)
        self.memory = self.read_memory()
        self.planner: Optional[PlanningAgent] = None
        self._plot_cache = None

    @classmethod
    def reset_memory(cls):
        """Keep only the first two opportunities, so the demo can be re-run"""
        data = []
        if os.path.exists(cls.MEMORY_FILENAME):
            with open(cls.MEMORY_FILENAME, "r") as file:
                data = json.load(file)
        with open(cls.MEMORY_FILENAME, "w") as file:
            json.dump(data[:2], file, indent=2)

    @classmethod
    def read_memory(cls) -> List[Opportunity]:
        if os.path.exists(cls.MEMORY_FILENAME):
            with open(cls.MEMORY_FILENAME, "r") as file:
                data = json.load(file)
            return [Opportunity(**item) for item in data]
        return []

    def write_memory(self) -> None:
        data = [opportunity.model_dump() for opportunity in self.memory]
        with open(self.MEMORY_FILENAME, "w") as file:
            json.dump(data, file, indent=2)

    def log(self, message: str):
        text = BG_BLUE + WHITE + "[Agent Framework] " + message + RESET
        logging.info(text)

    def init_agents_as_needed(self):
        if not self.planner:
            self.log("Initializing Agent Framework")
            self.planner = PlanningAgent(self.collection, provider=self.provider)
            self.log("Agent Framework is ready")

    def run(self) -> List[Opportunity]:
        """Run the planner, remember any new opportunity and return the full memory"""
        self.init_agents_as_needed()
        logging.info("Kicking off Planning Agent")
        result = self.planner.plan(memory=self.memory)
        logging.info(f"Planning Agent has completed and returned: {result}")
        if result:
            self.memory.append(result)
            self.write_memory()
        return self.memory

    def get_plot_data(self, max_datapoints: int = 800):
        """Reduce a sample of the vector store to 3D with t-SNE (computed once, then cached)"""
        if self._plot_cache is None:
            result = self.collection.get(include=["embeddings", "documents", "metadatas"], limit=max_datapoints)
            vectors = np.array(result["embeddings"])
            documents = result["documents"]
            categories = [m["category"] for m in result["metadatas"]]
            colors = [COLORS[CATEGORIES.index(c)] if c in CATEGORIES else "gray" for c in categories]
            hover = [f"Category: {c}<br>Text: {d[:50]}..." for c, d in zip(categories, documents)]
            reduced = TSNE(n_components=3, random_state=42, n_jobs=-1).fit_transform(vectors)
            self._plot_cache = (documents, reduced, colors, hover)
        return self._plot_cache


if __name__ == "__main__":
    DealAgentFramework().run()
