from typing import Literal
from pydantic import BaseModel, Field

PRODUCT_MAP = {"C": 0.0, "H": 1.0, "R": 2.0, "S": 3.0, "W": 4.0}


class TransactionRequest(BaseModel):
    TransactionAmt: float = Field(..., gt=0, description="Transaction amount > 0")
    ProductCD: Literal["W", "H", "C", "S", "R"]
    card1: float
    card2: float = -1.0
    card3: float = -1.0
    card5: float = -1.0
    addr1: float = -1.0
    C1: float = -1.0
    D1: float = -1.0


class RiskResponse(BaseModel):
    fraud_probability: float
    is_fraud: bool
    tx_count_prev: float
    amt_to_avg_ratio: float
    latency_ms: float