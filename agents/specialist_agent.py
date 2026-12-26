import modal

class SpecialistAgent:

    def __init__(self):
        print("SpecialistAgent __init__")
        Pricer = modal.Cls.from_name("pricer-service", "Pricer")
        self.pricer = Pricer()

    def get_price_for_item(self, description: str) -> float:
        print("SpecialistAgent getting price for the item")
        result = self.pricer.price.remote(description)
        return result    