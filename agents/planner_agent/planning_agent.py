import json
import os
import time
from typing import List, Optional

import litellm
from litellm.utils import function_to_dict

from agents.deal_finder.deals import Deal, DealSelection, Opportunity
from agents.deal_finder.scanner_agent import ScannerAgent
from agents.ensemble_agent import EnsembleAgent
from agents.push_notification.messaging_agent import MessagingAgent
from agents.rag.frontier_agent import GROQ_MODEL, OPENROUTER_MODEL


class PlanningAgent:
    """
    Coordinates the other agents by giving an LLM three tools and letting it decide how to use them:
    scan for deals (ScannerAgent), estimate their true value (EnsembleAgent), notify the user (MessagingAgent)
    """

    name = "Planning Agent"
    PROVIDERS = {
        "openrouter": (OPENROUTER_MODEL, "OPENROUTER_API_KEY"),
        "groq": (GROQ_MODEL, "GROQ_API_KEY"),
    }
    DEAL_THRESHOLD = 50
    MAX_TURNS = 10

    SYSTEM_PROMPT = """You find great deals on bargain products using your tools, and notify the user of the best bargain.
Use your tools in this order: first scan the internet for bargains, then estimate the true value of each of the deals,
then notify the user of the single deal with the biggest discount (estimated true value minus deal price).
Only notify the user about one deal, and only if its discount is more than $50."""

    USER_PROMPT = "Find a great deal on bargain products using your tools, and notify the user."

    def __init__(self, collection, provider: str = "openrouter", model: Optional[str] = None):
        """
        Create instances of the 3 Agents that this planner coordinates across, and set up the tools
        :param provider: which LLM drives the tool calls, "openrouter" or "groq" (both through LiteLLM)
        """
        self.log("Planning Agent is initializing")
        if provider not in self.PROVIDERS:
            raise ValueError(f"Unknown provider '{provider}'. Choose from {list(self.PROVIDERS)}.")
        self.provider = provider
        default_model, self.key_name = self.PROVIDERS[provider]
        self.model = model or default_model
        self.scanner = ScannerAgent()
        self.ensemble = EnsembleAgent(collection)
        self.messenger = MessagingAgent()
        self.memory: List[Opportunity] = []
        self.selection: Optional[DealSelection] = None
        self.opportunity: Optional[Opportunity] = None
        self.tool_functions = {
            fn.__name__: fn
            for fn in (self.scan_the_internet_for_bargains, self.estimate_true_value, self.notify_user_of_deal)
        }
        self.tools = [
            {"type": "function", "function": function_to_dict(fn)} for fn in self.tool_functions.values()
        ]
        self.log("Planning Agent is ready")

    def log(self, message: str):
        print(f"[{self.name}] {message}")

    # ----- The three tools the LLM can call -----

    def scan_the_internet_for_bargains(self) -> str:
        """ This tool scans the internet for great deals and gets a curated list of promising deals """
        self.log("Planning Agent is scanning the internet for bargains")
        self.selection = self.scanner.scan(memory=self.memory)
        if not self.selection:
            return json.dumps({"deals": []})
        return self.selection.model_dump_json()

    def estimate_true_value(self, description: str) -> str:
        """
        This tool estimates the true value of a product based on a text description of it
        """
        self.log(f"Planning Agent is estimating the true value of {description[:20]}...")
        estimate = self.ensemble.price(description)
        return f"Product {description} has an estimated true value of ${estimate:.2f}"

    def notify_user_of_deal(self, description: str, deal_price: float, estimated_true_value: float, url: str) -> str:
        """
        This tool notifies the user of a great deal, given a description of it, the price of the deal, and the estimated true value
        """
        self.log("Planning Agent is notifying the user of a deal")
        deal = self.find_deal(url) or Deal(product_description=description, price=deal_price, url=url)
        self.opportunity = Opportunity(
            deal=deal, estimate=estimated_true_value, discount=estimated_true_value - deal_price
        )
        self.messenger.notify(description, deal_price, estimated_true_value, url)
        return "notification sent ok"

    # ----- Plumbing -----

    def call_model(self, messages: list, retries: int = 6, wait_seconds: int = 15):
        """
        Call the LLM with the tools and return the assistant message (which may contain tool_calls).
        On a rate limit (e.g. Groq's tokens-per-minute cap) wait for the window to clear and try again;
        a reply with neither text nor tool calls is retried too.
        """
        if not os.getenv(self.key_name):
            raise EnvironmentError(f"{self.key_name} is not set in .env")
        for attempt in range(retries):
            try:
                response = litellm.completion(
                    model=self.model, messages=messages, tools=self.tools, max_tokens=2000
                )
            except litellm.RateLimitError:
                self.log(f"Planning Agent was rate limited - waiting {wait_seconds}s (attempt {attempt + 1}/{retries})")
                time.sleep(wait_seconds)
                continue
            message = response.choices[0].message
            if message.tool_calls or (message.content and message.content.strip()):
                return message
            self.log(f"Planning Agent got an empty reply from {self.model} - retrying")
        raise RuntimeError(f"{self.model} did not give a usable reply after {retries} attempts")

    def find_deal(self, url: str) -> Optional[Deal]:
        """Look up a deal from the latest scan by its URL"""
        if self.selection:
            for deal in self.selection.deals:
                if deal.url == url:
                    return deal
        return None

    def handle_tool_call(self, tool_calls) -> List[dict]:
        """
        Run each tool call requested by the model and return the "tool" messages to append to the conversation
        """
        results = []
        for tool_call in tool_calls:
            name = tool_call.function.name
            function = self.tool_functions.get(name)
            if function is None:
                content = f"Error: unknown tool '{name}'"
            else:
                try:
                    arguments = json.loads(tool_call.function.arguments or "{}")
                    content = function(**arguments)
                except Exception as e:
                    self.log(f"Planning Agent: tool {name} failed: {e}")
                    content = f"Error calling {name}: {e}"
            results.append({"role": "tool", "tool_call_id": tool_call.id, "content": content})
        return results

    def plan(self, memory: Optional[List[Opportunity]] = None) -> Optional[Opportunity]:
        """
        Run the full workflow: the LLM scans for deals, estimates their value and notifies the user of the best one
        :param memory: opportunities that have been surfaced in the past, so their deals are skipped
        :return: the Opportunity the user was notified about, or None if nothing was surfaced
        """
        self.log("Planning Agent is kicking off a run")
        self.memory = memory or []
        self.selection = None
        self.opportunity = None
        messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {"role": "user", "content": self.USER_PROMPT},
        ]
        for _ in range(self.MAX_TURNS):
            message = self.call_model(messages)
            if not message.tool_calls:
                self.log(f"Planning Agent: {message.content}")
                break
            messages.append(message)
            messages.extend(self.handle_tool_call(message.tool_calls))
        else:
            self.log(f"Planning Agent stopped after {self.MAX_TURNS} turns")
        if self.opportunity:
            self.log(f"Planning Agent has completed a run - notified of a deal with discount ${self.opportunity.discount:.2f}")
        else:
            self.log("Planning Agent has completed a run - nothing to notify")
        return self.opportunity
