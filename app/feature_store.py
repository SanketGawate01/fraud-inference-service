import redis.asyncio as redis


class RedisFeatureStore:
    def __init__(self, redis_url: str = "redis://redis:6379/0"):
        self.client = redis.from_url(redis_url, decode_responses=True)

    async def get_and_update_velocity(self, card_id: float, amount: float) -> tuple[float, float]:
        key = f"user:{int(card_id)}"
        data = await self.client.hgetall(key)

        prev_count = float(data.get("count", 0.0))
        prev_sum = float(data.get("sum", 0.0))

        avg_amt = (prev_sum / prev_count) if prev_count > 0 else 0.0
        amt_to_avg_ratio = (amount / avg_amt) if avg_amt > 0 else 1.0

        # Update Redis state atomically via pipeline
        pipe = self.client.pipeline()
        pipe.hset(key, mapping={"count": prev_count + 1, "sum": prev_sum + amount})
        pipe.expire(key, 86400)  # 24h TTL
        await pipe.execute()

        return prev_count, amt_to_avg_ratio

    async def close(self):
        await self.client.aclose()