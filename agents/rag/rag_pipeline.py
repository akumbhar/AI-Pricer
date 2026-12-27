import numpy as np
import chromadb
import plotly.graph_objects as go
from sentence_transformers import SentenceTransformer
from sklearn.manifold import TSNE

# Import Item class from your project module
from .items import Item


class ItemChromaPipeline:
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
    COLORS = ["cyan", "blue", "brown", "orange", "yellow", "green", "purple", "red"]

    def __init__(
        self,
        username: str = "ed-donner",
        lite_mode: bool = True,
        db_path: str = "products_vectorstore",
        collection_name: str = "products",
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ):
        """Initializes dataset target, SentenceTransformer encoder, and ChromaDB client."""
        self.username = username
        self.lite_mode = lite_mode
        self.dataset = f"{self.username}/items_lite" if self.lite_mode else f"{self.username}/items_full"

        self.encoder = SentenceTransformer(model_name)
        self.client = chromadb.PersistentClient(path=db_path)
        self.collection_name = collection_name
        self.collection = None

        self.train = []
        self.val = []
        self.test = []

    def fetch_data(self):
        """Loads train, val, and test splits via Item.from_hub()."""
        print(f"Loading '{self.dataset}' via Item.from_hub()...")
        self.train, self.val, self.test = Item.from_hub(self.dataset)
        print(f"Loaded {len(self.train):,} train, {len(self.val):,} val, {len(self.test):,} test items.")

    def _get_item_text(self, item) -> str:
        """Extracts descriptive text from an Item object."""
        return getattr(item, "summary", None) or getattr(item, "prompt", None) or getattr(item, "title", "")

    def build_chroma_store(self, limit: int = None, batch_size: int = 500, reset_collection: bool = True):
        """Encodes training items and persists them into ChromaDB in batches."""
        if not self.train:
            raise ValueError("Training data is empty. Call fetch_data() first.")

        if reset_collection:
            existing = [c.name for c in self.client.list_collections()]
            if self.collection_name in existing:
                self.client.delete_collection(self.collection_name)

        self.collection = self.client.get_or_create_collection(name=self.collection_name)

        items_to_process = self.train[:limit] if limit else self.train
        total = len(items_to_process)
        print(f"Encoding and storing {total:,} items into ChromaDB collection '{self.collection_name}'...")

        for start in range(0, total, batch_size):
            batch = items_to_process[start : start + batch_size]

            documents = [self._get_item_text(item) for item in batch]
            vectors = self.encoder.encode(documents, show_progress_bar=False).astype(float).tolist()
            metadatas = [
                {
                    "category": str(getattr(item, "category", "Unknown")),
                    "price": float(getattr(item, "price", 0.0)),
                    "title": str(getattr(item, "title", ""))[:200],
                }
                for item in batch
            ]
            ids = [f"doc_{i}" for i in range(start, start + len(batch))]

            self.collection.add(
                ids=ids,
                documents=documents,
                embeddings=vectors,
                metadatas=metadatas,
            )

        print(f"Saved {self.collection.count():,} vectors to ChromaDB.")

    def _ensure_collection(self):
        """Loads the persisted collection if it hasn't been set yet."""
        if self.collection is None:
            self.collection = self.client.get_collection(name=self.collection_name)
        return self.collection

    def vector(self, item):
        """Encodes an item's text into an embedding vector."""
        return self.encoder.encode(self._get_item_text(item))

    def find_similars(self, item, n_results: int = 5):
        """Returns (documents, prices) of the n most similar items in the vectorstore."""
        collection = self._ensure_collection()
        vec = self.vector(item)
        results = collection.query(query_embeddings=[vec.astype(float).tolist()], n_results=n_results)
        documents = results["documents"][0]
        prices = [m["price"] for m in results["metadatas"][0]]
        return documents, prices

    @staticmethod
    def make_context(similars, prices) -> str:
        """Builds the context block of similar products for an LLM prompt."""
        message = "For context, here are some other items that might be similar to the item you need to estimate.\n\n"
        for similar, price in zip(similars, prices):
            message += f"Potentially related product:\n{similar}\nPrice is ${price:.2f}\n\n"
        return message

    def messages_for(self, item, similars=None, prices=None):
        """Builds chat messages asking an LLM to estimate the item's price, with similar items as context."""
        if similars is None or prices is None:
            similars, prices = self.find_similars(item)
        message = (
            "Estimate the price of this product. Respond with the price, no explanation\n\n"
            f"{self._get_item_text(item)}\n\n"
        )
        message += self.make_context(similars, prices)
        return [{"role": "user", "content": message}]

    def _prepare_tsne_data(self, maximum_datapoints: int = 10_000):
        """Helper method to fetch embeddings, documents, categories, and colors from ChromaDB."""
        if self.collection is None:
            self.collection = self.client.get_collection(name=self.collection_name)

        result = self.collection.get(
            include=["embeddings", "documents", "metadatas"],
            limit=maximum_datapoints,
        )
        vectors = np.array(result["embeddings"])
        documents = result["documents"]
        categories = [metadata["category"] for metadata in result["metadatas"]]
        colors = [
            self.COLORS[self.CATEGORIES.index(c)] if c in self.CATEGORIES else "gray"
            for c in categories
        ]
        hover_texts = [f"Category: {c}<br>Text: {d[:50]}..." for c, d in zip(categories, documents)]

        return vectors, hover_texts, colors

    def visualize_2d(self, maximum_datapoints: int = 10_000):
        """Renders an interactive 2D Plotly t-SNE scatter plot of the Chroma vectorstore."""
        vectors, hover_texts, colors = self._prepare_tsne_data(maximum_datapoints)

        print(f"Running 2D t-SNE on {len(vectors):,} datapoints...")
        tsne = TSNE(n_components=2, random_state=42)
        reduced_vectors = tsne.fit_transform(vectors)

        fig = go.Figure(
            data=[
                go.Scatter(
                    x=reduced_vectors[:, 0],
                    y=reduced_vectors[:, 1],
                    mode="markers",
                    marker=dict(size=4, color=colors, opacity=0.7),
                    text=hover_texts,
                    hoverinfo="text",
                )
            ]
        )

        fig.update_layout(
            title="2D Chroma Vectorstore Visualization",
            scene=dict(xaxis_title="x", yaxis_title="y"),
            width=1200,
            height=800,
            margin=dict(r=20, b=10, l=10, t=40),
        )

        fig.show()
        return fig

    def visualize_3d(self, maximum_datapoints: int = 10_000):
        """Renders an interactive 3D Plotly t-SNE scatter plot of the Chroma vectorstore."""
        vectors, hover_texts, colors = self._prepare_tsne_data(maximum_datapoints)

        print(f"Running 3D t-SNE on {len(vectors):,} datapoints...")
        tsne = TSNE(n_components=3, random_state=42)
        reduced_vectors = tsne.fit_transform(vectors)

        fig = go.Figure(
            data=[
                go.Scatter3d(
                    x=reduced_vectors[:, 0],
                    y=reduced_vectors[:, 1],
                    z=reduced_vectors[:, 2],
                    mode="markers",
                    marker=dict(size=2, color=colors, opacity=0.7),
                    text=hover_texts,
                    hoverinfo="text",
                )
            ]
        )

        fig.update_layout(
            title="3D Chroma Vector Store Visualization",
            scene=dict(xaxis_title="x", yaxis_title="y", zaxis_title="z"),
            width=1200,
            height=800,
            margin=dict(r=20, b=10, l=10, t=40),
        )

        fig.show()
        return fig

