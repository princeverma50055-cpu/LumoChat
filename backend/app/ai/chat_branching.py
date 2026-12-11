from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import logging
import time
from typing import Any, AsyncGenerator, Dict, List, Literal, Optional, Tuple
import uuid

from app.ai.client import InferenceConfigurationError, ai_client
from app.ai.cognitive_pipeline import ThinkTagStreamFilter
from app.ai.registry import model_registry
from app.core.contracts import LumoErrorCode

logger = logging.getLogger("lumo.ai.chat_branching")

NodeRole = Literal["system", "user", "assistant"]


@dataclass
class BranchNode:
    id: str
    parent_id: Optional[str]
    role: NodeRole
    content: str
    model_slug: str = "lumo-pro"
    branch_label: str = "main"
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    children_ids: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "parent_id": self.parent_id,
            "role": self.role,
            "content": self.content,
            "model_slug": self.model_slug,
            "branch_label": self.branch_label,
            "created_at": self.created_at,
            "children_ids": list(self.children_ids),
            "metadata": dict(self.metadata),
        }


@dataclass
class ConversationTree:
    id: str
    user_id: str
    title: str
    root_id: str
    active_leaf_id: str
    nodes: Dict[str, BranchNode] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def get_leaf_ids(self) -> List[str]:
        return [nid for nid, node in self.nodes.items() if len(node.children_ids) == 0]

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "user_id": self.user_id,
            "title": self.title,
            "root_id": self.root_id,
            "active_leaf_id": self.active_leaf_id,
            "node_count": len(self.nodes),
            "branch_count": max(1, len(self.get_leaf_ids())),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


class ChatBranchingEngine:
    """
    Production Conversation Tree (Chat Branching) Engine for LUMO AI.
    Supports non-destructive message editing/forking, sibling branch navigation,
    Lowest Common Ancestor (LCA) branch diffing, Mermaid export, and live SSE streaming.
    """

    def __init__(self) -> None:
        self._trees: Dict[str, ConversationTree] = {}

    def create_tree(
        self,
        user_id: str = "default",
        title: str = "New Branched Conversation",
        system_prompt: str = "You are LUMO AI, an advanced helpful assistant.",
    ) -> ConversationTree:
        tree_id = f"tree-{uuid.uuid4().hex[:10]}"
        root_id = f"node-{uuid.uuid4().hex[:8]}"
        root = BranchNode(
            id=root_id,
            parent_id=None,
            role="system",
            content=system_prompt.strip()[:4000] or "You are LUMO AI.",
            branch_label="root",
        )
        tree = ConversationTree(
            id=tree_id,
            user_id=(user_id or "default").strip() or "default",
            title=title.strip()[:140] or "New Branched Conversation",
            root_id=root_id,
            active_leaf_id=root_id,
            nodes={root_id: root},
        )
        self._trees[tree_id] = tree
        return tree

    def list_trees(self, user_id: Optional[str] = None) -> List[Dict[str, Any]]:
        items = list(self._trees.values())
        if user_id:
            items = [t for t in items if t.user_id == user_id]
        items.sort(key=lambda t: t.updated_at, reverse=True)
        return [t.to_summary_dict() for t in items]

    def get_tree(self, tree_id: str) -> Optional[ConversationTree]:
        return self._trees.get(tree_id)

    def delete_tree(self, tree_id: str) -> bool:
        return self._trees.pop(tree_id, None) is not None

    def append_node(
        self,
        tree_id: str,
        parent_id: str,
        role: NodeRole,
        content: str,
        model_slug: str = "lumo-pro",
        branch_label: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> BranchNode:
        tree = self._trees.get(tree_id)
        if not tree:
            raise KeyError(f"Conversation tree '{tree_id}' not found.")
        parent = tree.nodes.get(parent_id)
        if not parent:
            raise KeyError(f"Parent node '{parent_id}' not found.")

        clean_content = (content or "").strip()[:32000]
        if not clean_content:
            raise ValueError("Node content cannot be empty.")

        node_id = f"node-{uuid.uuid4().hex[:8]}"
        label = (
            branch_label.strip()[:40]
            if branch_label and branch_label.strip()
            else (f"branch-{len(parent.children_ids) + 1}" if len(parent.children_ids) > 0 else parent.branch_label)
        )
        node = BranchNode(
            id=node_id,
            parent_id=parent_id,
            role=role,
            content=clean_content,
            model_slug=model_slug,
            branch_label=label,
            metadata=metadata or {},
        )
        parent.children_ids.append(node_id)
        tree.nodes[node_id] = node
        tree.active_leaf_id = node_id
        tree.updated_at = datetime.now(timezone.utc).isoformat()
        return node

    def fork_from_node(
        self,
        tree_id: str,
        node_id: str,
        new_content: str,
        branch_label: Optional[str] = None,
        model_slug: str = "lumo-pro",
    ) -> BranchNode:
        """
        Creates a sibling branch by attaching a new node to the target node's parent.
        Preserves the original node and its entire descendant subtree intact.
        """
        tree = self._trees.get(tree_id)
        if not tree:
            raise KeyError(f"Conversation tree '{tree_id}' not found.")
        target = tree.nodes.get(node_id)
        if not target or target.parent_id is None:
            raise ValueError("Cannot fork the root system node; select a user or assistant message.")

        parent = tree.nodes[target.parent_id]
        label = branch_label or f"fork-{len(parent.children_ids) + 1}"
        return self.append_node(
            tree_id=tree_id,
            parent_id=target.parent_id,
            role=target.role,
            content=new_content,
            model_slug=model_slug,
            branch_label=label,
            metadata={"forked_from": node_id},
        )

    def get_linear_path(self, tree_id: str, leaf_id: Optional[str] = None) -> List[BranchNode]:
        tree = self._trees.get(tree_id)
        if not tree:
            raise KeyError(f"Conversation tree '{tree_id}' not found.")

        cursor_id = leaf_id or tree.active_leaf_id
        if cursor_id not in tree.nodes:
            cursor_id = tree.root_id

        path: List[BranchNode] = []
        visited = set()
        while cursor_id and cursor_id in tree.nodes and cursor_id not in visited:
            visited.add(cursor_id)
            node = tree.nodes[cursor_id]
            path.append(node)
            cursor_id = node.parent_id
        path.reverse()
        return path

    def get_sibling_info(self, tree: ConversationTree, node_id: str) -> Dict[str, Any]:
        node = tree.nodes.get(node_id)
        if not node or not node.parent_id:
            return {"index": 0, "total": 1, "sibling_ids": [node_id]}
        parent = tree.nodes.get(node.parent_id)
        if not parent:
            return {"index": 0, "total": 1, "sibling_ids": [node_id]}
        siblings = list(parent.children_ids)
        idx = siblings.index(node_id) if node_id in siblings else 0
        return {"index": idx, "total": len(siblings), "sibling_ids": siblings}

    def switch_branch(self, tree_id: str, target_node_id: str) -> str:
        """
        Switches the active branch to pass through target_node_id,
        walking down to the latest leaf of that subtree.
        """
        tree = self._trees.get(tree_id)
        if not tree or target_node_id not in tree.nodes:
            raise KeyError("Target tree or node not found.")

        cursor = tree.nodes[target_node_id]
        visited = {cursor.id}
        while cursor.children_ids:
            next_id = cursor.children_ids[-1]
            if next_id in visited or next_id not in tree.nodes:
                break
            visited.add(next_id)
            cursor = tree.nodes[next_id]

        tree.active_leaf_id = cursor.id
        tree.updated_at = datetime.now(timezone.utc).isoformat()
        return cursor.id

    def compare_branches(
        self, tree_id: str, leaf_a_id: str, leaf_b_id: str
    ) -> Dict[str, Any]:
        """Finds the Lowest Common Ancestor (LCA) and returns both diverged branches side-by-side."""
        path_a = self.get_linear_path(tree_id, leaf_a_id)
        path_b = self.get_linear_path(tree_id, leaf_b_id)

        lca_index = -1
        for i in range(min(len(path_a), len(path_b))):
            if path_a[i].id == path_b[i].id:
                lca_index = i
            else:
                break

        lca_node = path_a[lca_index].to_dict() if lca_index >= 0 else None
        branch_a_div = [n.to_dict() for n in path_a[lca_index + 1 :]]
        branch_b_div = [n.to_dict() for n in path_b[lca_index + 1 :]]
        return {
            "tree_id": tree_id,
            "lca_node": lca_node,
            "branch_a_leaf": leaf_a_id,
            "branch_b_leaf": leaf_b_id,
            "branch_a_messages": branch_a_div,
            "branch_b_messages": branch_b_div,
        }

    def export_mermaid(self, tree_id: str) -> str:
        tree = self._trees.get(tree_id)
        if not tree:
            return "graph TD\n  empty[Tree not found]"

        lines = ["graph TD"]
        active_ids = {n.id for n in self.get_linear_path(tree_id)}
        for nid, node in tree.nodes.items():
            safe_id = nid.replace("-", "_")
            snippet = node.content.replace('"', "'").replace("\n", " ")[:36]
            label = f"{node.role.upper()}: {snippet}"
            lines.append(f'  {safe_id}["{label}"]')
            if nid in active_ids:
                lines.append(f"  style {safe_id} fill:#f97316,color:#0b1120,stroke:#fff")
            for cid in node.children_ids:
                lines.append(f"  {safe_id} --> {cid.replace('-', '_')}")
        return "\n".join(lines)

    def serialize_tree_view(self, tree_id: str) -> Dict[str, Any]:
        tree = self._trees.get(tree_id)
        if not tree:
            raise KeyError(f"Conversation tree '{tree_id}' not found.")

        active_path = self.get_linear_path(tree_id)
        active_serialized = []
        for node in active_path:
            d = node.to_dict()
            d["sibling_info"] = self.get_sibling_info(tree, node.id)
            active_serialized.append(d)

        leaves = [
            {
                "leaf_id": lid,
                "branch_label": tree.nodes[lid].branch_label,
                "preview": tree.nodes[lid].content[:80],
                "role": tree.nodes[lid].role,
            }
            for lid in tree.get_leaf_ids()
        ]

        return {
            "tree": tree.to_summary_dict(),
            "active_path": active_serialized,
            "all_nodes": [n.to_dict() for n in tree.nodes.values()],
            "leaves": leaves,
            "mermaid": self.export_mermaid(tree_id),
        }

    async def stream_branch_reply(
        self,
        tree_id: str,
        parent_node_id: str,
        user_content: str,
        model_slug: str = "lumo-pro",
        branch_label: Optional[str] = None,
        is_fork_of_node_id: Optional[str] = None,
        request_id: Optional[str] = None,
    ) -> AsyncGenerator[Dict[str, Any], None]:
        req_id = request_id or f"br-{uuid.uuid4().hex[:10]}"
        t0 = time.perf_counter()

        tree = self._trees.get(tree_id)
        if not tree:
            yield {"event": "error", "data": {"code": "NOT_FOUND", "error": "Conversation tree not found."}}
            return

        # 1. Attach user message (either normal reply or non-destructive fork)
        try:
            if is_fork_of_node_id:
                user_node = self.fork_from_node(
                    tree_id=tree_id,
                    node_id=is_fork_of_node_id,
                    new_content=user_content,
                    branch_label=branch_label,
                    model_slug=model_slug,
                )
            else:
                user_node = self.append_node(
                    tree_id=tree_id,
                    parent_id=parent_node_id,
                    role="user",
                    content=user_content,
                    model_slug=model_slug,
                    branch_label=branch_label,
                )
        except Exception as exc:
            yield {"event": "error", "data": {"code": "INVALID_NODE", "error": str(exc)}}
            return

        yield {
            "event": "user_node_created",
            "data": {"node": user_node.to_dict(), "active_leaf_id": tree.active_leaf_id},
        }

        # 2. Honest LLM readiness check
        if not ai_client.is_configured():
            yield {
                "event": "error",
                "data": {
                    "code": LumoErrorCode.MODEL_NOT_CONFIGURED.value,
                    "error": (
                        "MODEL_NOT_CONFIGURED — Your branched message was saved in the tree, "
                        "but no self-hosted inference server (LUMO_INFERENCE_BASE_URL) is connected to generate a reply."
                    ),
                },
            }
            return

        # 3. Build ancestor context strictly for this branch
        path_nodes = self.get_linear_path(tree_id, user_node.id)
        messages = [{"role": n.role, "content": n.content} for n in path_nodes]

        model = model_registry.get_model(model_slug)
        backend = ai_client.resolve_backend_type()
        url = ai_client._resolve_chat_completions_url(backend)
        http_client = ai_client._get_async_http()

        payload = {
            "model": model.resolve_upstream_model(),
            "messages": messages,
            "temperature": 0.6,
            "max_tokens": min(4096, model.max_output_tokens),
            "stream": True,
        }

        think_filter = ThinkTagStreamFilter()
        collected: List[str] = []
        try:
            async with http_client.stream("POST", url, json=payload, timeout=150.0, headers=ai_client._build_request_headers(ai_client.resolve_backend_type(), stream=True)) as resp:
                if resp.status_code >= 400:
                    raise InferenceConfigurationError(
                        LumoErrorCode.AI_SERVICE_UNAVAILABLE,
                        f"Inference server returned HTTP {resp.status_code}",
                    )
                async for line in resp.aiter_lines():
                    if ai_client.is_cancelled(req_id):
                        break
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                        delta = (
                            ((chunk.get("choices") or [{}])[0].get("delta") or {}).get("content")
                            or ""
                        )
                        if delta:
                            clean_delta = think_filter.feed(delta)
                            if clean_delta:
                                collected.append(clean_delta)
                                yield {
                                    "event": "token",
                                    "data": {"delta": clean_delta, "model": model.slug},
                                }
                    except json.JSONDecodeError:
                        continue

            tail = think_filter.flush()
            if tail:
                collected.append(tail)
                yield {"event": "token", "data": {"delta": tail, "model": model.slug}}

        except Exception as exc:
            yield {"event": "error", "data": {"code": "AI_SERVICE_UNAVAILABLE", "error": str(exc)}}
            return

        assistant_text = "".join(collected).strip() or "(Empty response)"
        assistant_node = self.append_node(
            tree_id=tree_id,
            parent_id=user_node.id,
            role="assistant",
            content=assistant_text,
            model_slug=model.slug,
            branch_label=user_node.branch_label,
            metadata={"latency_ms": round((time.perf_counter() - t0) * 1000.0, 2)},
        )

        yield {
            "event": "done",
            "data": {
                "request_id": req_id,
                "assistant_node": assistant_node.to_dict(),
                "active_leaf_id": tree.active_leaf_id,
                "total_latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            },
        }


chat_branching_engine = ChatBranchingEngine()
