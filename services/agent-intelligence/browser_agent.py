class BrowserAgent:
    _IS_STUB = True
    async def process(self, payload: dict) -> dict:
        return {'module': 'BrowserAgent', 'status': 'NOT_IMPLEMENTED'}
