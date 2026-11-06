class DocumentProcessor:
    _IS_STUB = True
    async def process(self, payload: dict) -> dict:
        return {'module': 'DocumentProcessor', 'status': 'NOT_IMPLEMENTED'}
