class HealthMonitor:
    _IS_STUB = True
    async def process(self, payload: dict) -> dict:
        return {'module': 'HealthMonitor', 'status': 'NOT_IMPLEMENTED'}
