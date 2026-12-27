from agents.specialist_agent import SpecialistAgent
from agents.rag.frontier_agent import FrontierAgent


class EnsembleAgent:
    name = "Ensemble Agent"

    # Weights must add up to 1.0
    OPENROUTER_WEIGHT = 0.8
    GROQ_WEIGHT = 0.1
    SPECIALIST_WEIGHT = 0.1

    def __init__(self, collection):
        """
        Create an instance of Ensemble, by creating each of the models:
        a Frontier Agent on OpenRouter, a Frontier Agent on Groq, and the fine-tuned Specialist Agent on Modal
        """
        self.log("Initializing Ensemble Agent")
        self.specialist = SpecialistAgent()
        self.openrouter = FrontierAgent(collection, provider="openrouter")
        self.groq = FrontierAgent(collection, provider="groq")
        self.log("Ensemble Agent is ready")

    def log(self, message: str):
        print(f"[{self.name}] {message}")

    def price(self, description: str) -> float:
        """
        Run this ensemble model
        Ask each of the models to price the product, then return the weighted average:
        80% OpenRouter, 10% Groq, 10% Specialist
        :param description: the description of a product
        :return: an estimate of its price
        """
        self.log("Running Ensemble Agent")
        openrouter = self.openrouter.price(description)
        groq = self.groq.price(description)
        specialist = self.specialist.get_price_for_item(description)
        combined = (
            openrouter * self.OPENROUTER_WEIGHT
            + groq * self.GROQ_WEIGHT
            + specialist * self.SPECIALIST_WEIGHT
        )
        self.log(
            f"Ensemble Agent complete - openrouter ${openrouter:.2f}, groq ${groq:.2f}, "
            f"specialist ${specialist:.2f} -> returning ${combined:.2f}"
        )
        return combined
