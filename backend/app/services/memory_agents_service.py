from datetime import datetime, timezone
import re
from typing import List, Optional
from uuid import UUID
try:
    from sqlalchemy.ext.asyncio import AsyncSession
    from app.agents.react_engine import LumoReActEngine, lumo_react_engine
    from app.models.ai_agents import Agent, AgentRun, Memory
    from app.rag.embedder import LocalEmbeddingGenerator, embedding_generator
    from app.repositories.memory_agents_repo import AgentRepository, AgentRunRepository, AgentToolRepository, MemoryRepository
    from app.schemas.memory_agents import AgentCreateRequest, AgentOut, AgentRunCreateRequest, AgentRunOut, AgentToolOut, MemoryCreateRequest, MemoryOut, MemoryRecallRequest, MemoryRecallResponse, MemoryUpdateRequest
    from app.services.rag_service import LumoRAGService
except ImportError:
    AsyncSession = LumoReActEngine = lumo_react_engine = Agent = AgentRun = Memory = LocalEmbeddingGenerator = embedding_generator = AgentRepository = AgentRunRepository = AgentToolRepository = MemoryRepository = AgentCreateRequest = AgentOut = AgentRunCreateRequest = AgentRunOut = AgentToolOut = MemoryCreateRequest = MemoryOut = MemoryRecallRequest = MemoryRecallResponse = MemoryUpdateRequest = LumoRAGService = object  # type: ignore

class ConversationHistoryManager:
    # Manages conversation auto-titling, search, pin/archive metadata, and Markdown/TXT/JSON export.

    @staticmethod
    def generate_title(first_message: str) -> str:
        cleaned = re.sub(r"\s+", " ", (first_message or "").strip())
        if not cleaned:
            return "New LUMO Conversation"
        return cleaned[:48] + ("..." if len(cleaned) > 48 else "")

    @staticmethod
    def export_conversation(title: str, messages: List[dict], fmt: str = "markdown") -> str:
        fmt_clean = (fmt or "markdown").lower().strip()
        if fmt_clean == "json":
            import json
            return json.dumps({"title": title, "messages": messages}, indent=2, ensure_ascii=False)
        if fmt_clean in ("txt", "text"):
            lines = [f"Title: {title}", "=" * 48]
            for m in messages:
                lines.append(f"[{str(m.get('role', 'user')).upper()}] ({m.get('created_at', '')}):\n{m.get('content', '')}\n")
            return "\n".join(lines)
        lines = [f"# {title}\n"]
        for m in messages:
            role = str(m.get("role", "user")).capitalize()
            lines.append(f"### {role}\n\n{m.get('content', '')}\n")
        return "\n".join(lines)


class LumoMemoryService:
    SENSITIVE_MEMORY_PATTERNS = [
        re.compile(r"\b(?:password|passwd|pwd|otp|one[-\s]?time[-\s]?password|cvv|pin\s*(?:is|:)|api[_-]?key|secret[_-]?key|private[_-]?key|access[_-]?token|bearer\s+[a-z0-9_\-\.]+)\b", re.IGNORECASE),
        re.compile(r"\b(?:sk-[a-zA-Z0-9]{16,}|ghp_[a-zA-Z0-9]{20,}|AIza[0-9A-Za-z\-_]{20,})\b"),
        re.compile(r"\b(?:bank\s+account|ifsc|iban|credit\s+card|debit\s+card|aadhaar|pan\s+card)\b", re.IGNORECASE),
    ]

    FACT_PATTERNS = [
        re.compile(r"\b(?:my name is|i am|i'm|i work as|i work at|i live in|i prefer|my stack is)\s+([^.!?\n]{3,120})", re.IGNORECASE),
        re.compile(r"\b(?:remember that|always use|please remember)\s+([^.!?\n]{3,160})", re.IGNORECASE),
    ]

    def __init__(
        self,
        session: AsyncSession,
        tenant_id: UUID,
        user_id: UUID,
        embedder: LocalEmbeddingGenerator = embedding_generator,
    ):
        self.session = session
        self.tenant_id = tenant_id
        self.user_id = user_id
        self.embedder = embedder
        self.mem_repo = MemoryRepository(session, tenant_id)

    @classmethod
    def contains_sensitive_secret(cls, text: str) -> bool:
        raw = (text or "").strip()
        return any(pat.search(raw) for pat in cls.SENSITIVE_MEMORY_PATTERNS)

    async def create_memory(self, payload: MemoryCreateRequest) -> MemoryOut:
        if self.contains_sensitive_secret(payload.memory_text):
            raise ValueError("Refused to store sensitive secret (password, OTP, API key, bank detail, or private key) in user memory.")
        vec = await self.embedder.embed_query(payload.memory_text)
        mem: Memory = await self.mem_repo.create(
            user_id=self.user_id,
            memory_text=payload.memory_text.strip(),
            embedding=vec,
            importance_score=payload.importance_score,
        )
        await self.session.commit()
        await self.session.refresh(mem)
        return MemoryOut.model_validate(mem)

    async def list_memories(self, limit: int = 50, offset: int = 0) -> List[MemoryOut]:
        items = await self.mem_repo.list_for_user(self.user_id, limit=limit, offset=offset)
        return [MemoryOut.model_validate(m) for m in items]

    async def update_memory(self, memory_id: UUID, payload: MemoryUpdateRequest) -> MemoryOut:
        mem = await self.mem_repo.get_by_id(memory_id)
        if mem is None or mem.user_id != self.user_id:
            raise PermissionError("Memory record not found or access denied.")

        if payload.memory_text is not None:
            if self.contains_sensitive_secret(payload.memory_text):
                raise ValueError("Refused to store sensitive secret in user memory.")
            mem.memory_text = payload.memory_text.strip()
            mem.embedding = await self.embedder.embed_query(mem.memory_text)
        if payload.importance_score is not None:
            mem.importance_score = payload.importance_score

        await self.session.commit()
        await self.session.refresh(mem)
        return MemoryOut.model_validate(mem)

    async def delete_memory(self, memory_id: UUID) -> bool:
        mem = await self.mem_repo.get_by_id(memory_id)
        if mem is None or mem.user_id != self.user_id:
            raise PermissionError("Memory record not found or access denied.")
        deleted = await self.mem_repo.delete_by_id(memory_id)
        await self.session.commit()
        return deleted

    async def recall(self, payload: MemoryRecallRequest) -> MemoryRecallResponse:
        query_vec = await self.embedder.embed_query(payload.query)
        hits = await self.mem_repo.recall_relevant_memories(
            user_id=self.user_id,
            query_embedding=query_vec,
            top_k=payload.top_k,
            min_similarity=payload.min_similarity,
        )
        return MemoryRecallResponse(query=payload.query, hits=hits)

    @classmethod
    def extract_candidate_facts(cls, user_message: str) -> List[str]:
        candidates: List[str] = []
        for pattern in cls.FACT_PATTERNS:
            for match in pattern.finditer(user_message):
                fact = match.group(0).strip()
                if fact and not cls.contains_sensitive_secret(fact) and not cls.contains_sensitive_secret(user_message) and fact not in candidates:
                    candidates.append(fact)
        return candidates

    async def auto_extract_from_turn(self, user_message: str) -> List[MemoryOut]:
        saved: List[MemoryOut] = []
        for fact in self.extract_candidate_facts(user_message):
            mem_out = await self.create_memory(
                MemoryCreateRequest(memory_text=fact, importance_score=0.75)
            )
            saved.append(mem_out)
        return saved


class LumoAgentService:
    def __init__(
        self,
        session: AsyncSession,
        tenant_id: UUID,
        user_id: UUID,
        react_engine: LumoReActEngine = lumo_react_engine,
    ):
        self.session = session
        self.tenant_id = tenant_id
        self.user_id = user_id
        self.react_engine = react_engine

        self.agent_repo = AgentRepository(session, tenant_id)
        self.tool_repo = AgentToolRepository(session, tenant_id)
        self.run_repo = AgentRunRepository(session, tenant_id)
        self.memory_service = LumoMemoryService(session, tenant_id, user_id)
        self.rag_service = LumoRAGService(session, tenant_id, user_id)

    async def create_agent(self, payload: AgentCreateRequest) -> AgentOut:
        agent: Agent = await self.agent_repo.create(
            creator_id=self.user_id,
            name=payload.name,
            description=payload.description,
            system_instructions=payload.system_instructions,
            model_slug=payload.model_slug,
        )

        tool_outs: List[AgentToolOut] = []
        for t_cfg in payload.tools:
            db_tool = await self.tool_repo.create(
                agent_id=agent.id,
                tool_name=t_cfg.tool_name,
                tool_config_json=t_cfg.tool_config_json,
            )
            tool_outs.append(AgentToolOut.model_validate(db_tool))

        await self.session.commit()
        await self.session.refresh(agent)

        return AgentOut(
            id=agent.id,
            tenant_id=agent.tenant_id,
            creator_id=agent.creator_id,
            name=agent.name,
            description=agent.description,
            system_instructions=agent.system_instructions,
            model_slug=agent.model_slug,
            tools=tool_outs,
            created_at=agent.created_at,
        )

    async def list_agents(self) -> List[AgentOut]:
        agents = await self.agent_repo.list_for_creator(self.user_id)
        results: List[AgentOut] = []
        for ag in agents:
            tools = await self.tool_repo.list_for_agent(ag.id)
            results.append(
                AgentOut(
                    id=ag.id,
                    tenant_id=ag.tenant_id,
                    creator_id=ag.creator_id,
                    name=ag.name,
                    description=ag.description,
                    system_instructions=ag.system_instructions,
                    model_slug=ag.model_slug,
                    tools=[AgentToolOut.model_validate(t) for t in tools],
                    created_at=ag.created_at,
                )
            )
        return results

    async def execute_agent_run(
        self, agent_id: UUID, payload: AgentRunCreateRequest
    ) -> AgentRunOut:
        agent = await self.agent_repo.get_by_id(agent_id)
        if agent is None:
            raise ValueError("Agent not found in tenant scope.")

        bound_tools = await self.tool_repo.list_for_agent(agent.id)
        enabled_tool_names = [t.tool_name for t in bound_tools]

        run_record: AgentRun = await self.run_repo.create(
            agent_id=agent.id,
            user_id=self.user_id,
            status="running",
            steps_json=[],
        )
        await self.session.commit()

        async def rag_lookup(query: str) -> str:
            blocks, _ = await self.rag_service.retrieve_and_record_citations(
                query=query,
                library_ids=payload.library_ids,
                top_k=3,
            )
            return "\n\n".join(blocks) if blocks else "No matching chunks in LUMO Library."

        async def memory_lookup(query: str) -> str:
            res = await self.memory_service.recall(MemoryRecallRequest(query=query, top_k=3))
            if not res.hits:
                return "No relevant user memories found."
            return "\n".join(f"- {h.memory_text} (score={h.hybrid_rank_score})" for h in res.hits)

        try:
            traces, final_answer = await self.react_engine.execute_agent_loop(
                goal=payload.goal,
                system_instructions=agent.system_instructions,
                model_slug=agent.model_slug,
                enabled_tools=enabled_tool_names,
                max_iterations=payload.max_iterations,
                rag_callback=rag_lookup,
                memory_callback=memory_lookup,
            )
            run_record.status = "completed"
            run_record.steps_json = [t.model_dump() for t in traces]
            run_record.completed_at = datetime.now(timezone.utc)
        except Exception as exc:
            run_record.status = "failed"
            run_record.steps_json = [{"step_number": 1, "thought": f"Execution failed: {exc}"}]
            run_record.completed_at = datetime.now(timezone.utc)
            final_answer = f"Agent execution failed: {exc}"

        await self.session.commit()
        await self.session.refresh(run_record)

        return AgentRunOut(
            id=run_record.id,
            tenant_id=run_record.tenant_id,
            agent_id=run_record.agent_id,
            user_id=run_record.user_id,
            status=run_record.status,  # type: ignore[arg-type]
            steps_json=run_record.steps_json,
            final_output=final_answer,
            created_at=run_record.created_at,
            completed_at=run_record.completed_at,
        )
