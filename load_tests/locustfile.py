import random
from locust import HttpUser, task, between

class FraudAPIUser(HttpUser):
    wait_time = between(0.01, 0.05)

    @task
    def predict_transaction(self):
        # 500 returning users simulate karne ke liye card1 range
        payload = {
            "TransactionAmt": round(random.uniform(10.0, 1500.0), 2),
            "ProductCD": random.choice(["W", "H", "C", "S", "R"]),
            "card1": random.randint(1000, 1500),
            "card2": 321.0,
            "card3": 150.0,
            "card5": 226.0,
            "addr1": 315.0,
            "C1": 1.0,
            "D1": 14.0,
        }
        self.client.post("/predict", json=payload)