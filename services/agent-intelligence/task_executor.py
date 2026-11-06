class TaskExecutor:
    _IS_STUB = True
    async def process(self, payload: dict) -> dict:
        return {'module': 'TaskExecutor', 'status': 'NOT_IMPLEMENTED'}
