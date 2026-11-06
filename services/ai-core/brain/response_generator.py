class ResponseGenerator:
    _IS_STUB = True
    async def process(self, payload: dict) -> dict:
        return {'module': 'ResponseGenerator', 'status': 'NOT_IMPLEMENTED'}
