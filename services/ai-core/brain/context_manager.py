class ContextManager:
    _IS_STUB = True
    async def process(self, payload: dict) -> dict:
        return {'module': 'ContextManager', 'status': 'NOT_IMPLEMENTED'}
