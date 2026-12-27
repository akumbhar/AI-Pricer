import modal


class SpecialistAgent:
    name = "Specialist Agent"

    def __init__(self):
        """
        Set up this instance by connecting to the fine-tuned Pricer service deployed on Modal
        """
        self.log("Initializing Specialist Agent")
        self.log("Specialist Agent is connecting to the Modal service pricer-service")
        Pricer = modal.Cls.from_name("pricer-service", "Pricer")
        self.pricer = Pricer()
        self.log("Specialist Agent is ready")

    def log(self, message: str):
        print(f"[{self.name}] {message}")

    def get_price_for_item(self, description: str) -> float:
        """
        Make a remote call to the fine-tuned model on Modal to estimate the price of the described product
        :param description: a description of the product
        :return: an estimate of the price
        """
        self.log(f"Specialist Agent is estimating: {description[:100]!r}")
        self.log("Specialist Agent is calling the fine-tuned model on Modal (a cold start can take a few minutes)")
        result = self.pricer.price.remote(description)
        self.log(f"Specialist Agent completed - predicting ${result:.2f}")
        return result
