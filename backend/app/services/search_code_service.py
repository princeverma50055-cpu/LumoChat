import time
from typing import List, Optional
from uuid import UUID
from sqlalchemy.ext.asyncio import AsyncSession

from app.ai.orchestrator import AIOrchestrator, ai_orchestrator
from app.code.sandbox import IsolatedCodeSandboxRunner, SandboxExecutionResult, sandbox_runner
from app.repositories.search_code_repo import CodeSandboxRepository, SearchQueryRepository
from app.schemas.ai import InferenceGenerateRequest
from app.schemas.search_code import (
    CodeExecutionRequest,
    SearchResultItem,
    WebSearchRequest,
    WebSearchResponse,
)
from app.search.engine import LumoSearchEngine, lumo_search_engine

class LumoSearchService:
    def __init__(
        self,
        session: AsyncSession,
        tenant_id: UUID,
        user_id: UUID,
        engine: LumoSearchEngine = lumo_search_engine,
        orchestrator: AIOrchestrator = ai_orchestrator,
    ):
        self.session = session
        self.tenant_id = tenant_id
        self.user_id = user_id
        self.engine = engine
        self.orchestrator = orchestrator
        self.query_repo = SearchQueryRepository(session, tenant_id)

    async def execute_search(self, payload: WebSearchRequest) -> WebSearchResponse:
        start_t = time.perf_counter()
        results: List[SearchResultItem] = await self.engine.search_and_extract(
            query=payload.query,
            max_results=payload.max_results,
            scrape_top_n=payload.scrape_top_n,
        )

        synthesized_answer: Optional[str] = None
        if payload.synthesize_answer and results:
            context_blocks = [
                f"[{r.index}] Title: {r.title}\nURL: {r.url}\nContent: {r.extracted_content or r.snippet}"
                for r in results
            ]
            prompt = (
                f"User Search Query: {payload.query}\n\n"
                f"Web Search Results & Extracted Content:\n" + "\n\n".join(context_blocks) + "\n\n"
                "Instructions: Synthesize a comprehensive, professional answer grounded strictly in the provided search results. "
                "Include inline citation numbers like [1], [2] referencing the source URLs."
            )
            inf_req = InferenceGenerateRequest(
                model_slug=payload.model_slug,
                prompt=prompt,
                system_prompt="You are LUMO SEARCH, a private self-hosted web search aggregator and citation synthesizer.",
                temperature=0.3,
                max_tokens=1500,
                stream=False,
            )
            try:
                answer, _ = await self.orchestrator.generate_complete(inf_req)
                synthesized_answer = answer
            except Exception:
                synthesized_answer = "Synthesized summary unavailable due to AI engine timeout."

        latency_ms = int((time.perf_counter() - start_t) * 1000)
        results_dicts = [r.model_dump() for r in results]

        db_query = await self.query_repo.create(
            user_id=self.user_id,
            query_text=payload.query,
            results_json=results_dicts,
        )
        await self.session.commit()
        await self.session.refresh(db_query)

        return WebSearchResponse(
            search_id=db_query.id,
            query_text=payload.query,
            synthesized_answer=synthesized_answer,
            results=results,
            latency_ms=latency_ms,
            created_at=db_query.created_at,
        )

class LumoCodeService:
    def __init__(
        self,
        session: AsyncSession,
        tenant_id: UUID,
        user_id: UUID,
        runner: IsolatedCodeSandboxRunner = sandbox_runner,
        orchestrator: AIOrchestrator = ai_orchestrator,
    ):
        self.session = session
        self.tenant_id = tenant_id
        self.user_id = user_id
        self.runner = runner
        self.orchestrator = orchestrator
        self.sandbox_repo = CodeSandboxRepository(session, tenant_id)

    async def execute_code(self, payload: CodeExecutionRequest) -> SandboxExecutionResult:
        res: SandboxExecutionResult = await self.runner.execute(
            language=payload.language,
            source_code=payload.source_code,
            stdin=payload.stdin,
            timeout_seconds=payload.timeout_seconds,
        )

        await self.sandbox_repo.create(
            user_id=self.user_id,
            language=payload.language,
            source_code=payload.source_code,
            stdout=res.stdout,
            stderr=res.stderr,
            exit_code=res.exit_code,
        )
        await self.session.commit()
        return res
