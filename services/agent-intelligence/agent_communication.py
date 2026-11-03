from __future__ import annotations

import hashlib
import hmac
import time
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional


class Performative(str, Enum):
    CFP = "call_for_proposal"
    PROPOSE = "propose"
    ACCEPT_PROPOSAL = "accept_proposal"
    INFORM = "inform"
    REQUEST = "request"
    CRITIQUE = "critique"
    VOTE = "vote"
    FAILURE = "failure"


@dataclass
class AgentACLMessage:
    message_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    conversation_id: str = ""
    sender_id: str = ""
    receiver_id: str = ""  # Use "*" or "topic:<name>" for broadcast/pub-sub
    performative: Performative = Performative.INFORM
    payload: Dict[str, Any] = field(default_factory=dict)
    vector_clock: Dict[str, int] = field(default_factory=dict)
    reply_to: Optional[str] = None
    hmac_signature: str = ""
    timestamp: float = field(default_factory=time.time)


class AgentCommunicationBus:
    """
    Zero-trust inter-agent communication bus with Lamport/Vector Clock causal
    ordering, HMAC-SHA256 authentication, and Dead-Letter Queue (DLQ) capture.
    """

    def __init__(self, bus_secret: str = "lumo-agent-bus-hmac-2026") -> None:
        self.bus_secret = bus_secret.encode("utf-8")
        self._mailboxes: Dict[str, List[AgentACLMessage]] = defaultdict(list)
        self._topic_subscribers: Dict[str, List[str]] = defaultdict(list)
        self._vector_clocks: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self.dead_letter_queue: List[AgentACLMessage] = []
        self.audit_log: List[AgentACLMessage] = []

    def register_agent(self, agent_id: str, topics: Optional[List[str]] = None) -> None:
        self._mailboxes.setdefault(agent_id, [])
        self._vector_clocks[agent_id][agent_id] += 0
        for topic in topics or []:
            if agent_id not in self._topic_subscribers[topic]:
                self._topic_subscribers[topic].append(agent_id)

    def send_message(
        self,
        conversation_id: str,
        sender_id: str,
        receiver_id: str,
        performative: Performative,
        payload: Dict[str, Any],
        reply_to: Optional[str] = None,
    ) -> AgentACLMessage:
        # Increment sender's component in its local vector clock
        self._vector_clocks[sender_id][sender_id] += 1
        vc_snapshot = dict(self._vector_clocks[sender_id])

        msg = AgentACLMessage(
            conversation_id=conversation_id,
            sender_id=sender_id,
            receiver_id=receiver_id,
            performative=performative,
            payload=payload,
            vector_clock=vc_snapshot,
            reply_to=reply_to,
        )
        msg.hmac_signature = self._compute_hmac(msg)
        self.audit_log.append(msg)

        # Deliver to direct recipient, broadcast "*", or pub/sub "topic:<name>"
        if receiver_id == "*":
            for target_id in list(self._mailboxes.keys()):
                if target_id != sender_id:
                    self._deliver_to_mailbox(target_id, msg)
        elif receiver_id.startswith("topic:"):
            topic_name = receiver_id.split(":", 1)[1]
            subscribers = self._topic_subscribers.get(topic_name, [])
            if not subscribers:
                self.dead_letter_queue.append(msg)
            for sub_id in subscribers:
                if sub_id != sender_id:
                    self._deliver_to_mailbox(sub_id, msg)
        elif receiver_id in self._mailboxes:
            self._deliver_to_mailbox(receiver_id, msg)
        else:
            self.dead_letter_queue.append(msg)

        return msg

    def receive_messages(self, agent_id: str) -> List[AgentACLMessage]:
        inbox = list(self._mailboxes.get(agent_id, []))
        self._mailboxes[agent_id].clear()
        verified_msgs: List[AgentACLMessage] = []

        for msg in inbox:
            if not hmac.compare_digest(msg.hmac_signature, self._compute_hmac(msg)):
                self.dead_letter_queue.append(msg)
                continue
            # Merge incoming vector clock with receiver's vector clock
            for peer_id, count in msg.vector_clock.items():
                self._vector_clocks[agent_id][peer_id] = max(
                    self._vector_clocks[agent_id][peer_id], count
                )
            self._vector_clocks[agent_id][agent_id] += 1
            verified_msgs.append(msg)

        return verified_msgs

    def _deliver_to_mailbox(self, target_id: str, msg: AgentACLMessage) -> None:
        self._mailboxes[target_id].append(msg)

    def _compute_hmac(self, msg: AgentACLMessage) -> str:
        canonical = (
            f"{msg.message_id}:{msg.conversation_id}:{msg.sender_id}:"
            f"{msg.receiver_id}:{msg.performative.value}:{sorted(msg.payload.items())}"
        ).encode("utf-8")
        return hmac.new(self.bus_secret, canonical, hashlib.sha256).hexdigest()
