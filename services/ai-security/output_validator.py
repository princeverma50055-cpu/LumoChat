class OutputValidator:
    _IS_STUB = True
    async def process(self, payload: dict) -> dict:
        return {'module': 'OutputValidator', 'status': 'NOT_IMPLEMENTED'}
