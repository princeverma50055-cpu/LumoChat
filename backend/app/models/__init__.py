from __future__ import annotations

from pathlib import Path
import pkgutil

from sqlalchemy.orm import DeclarativeBase

_REPO_ROOT = next(
    (p for p in Path(__file__).resolve().parents if (p / "backend" / "app").is_dir()),
    Path(__file__).resolve().parents[1],
)
_REL = "models"
_ORDERED = [
    str((_REPO_ROOT / "backend" / "app" / _REL).resolve()),
    str((_REPO_ROOT / "app" / _REL).resolve()),
    str((_REPO_ROOT / "services" / "api" / "app" / _REL).resolve()),
]
__path__ = [d for d in _ORDERED if Path(d).is_dir()] + [
    p for p in pkgutil.extend_path(__path__, __name__) if str(Path(p).resolve()) not in _ORDERED
]


class Base(DeclarativeBase):
    """Canonical SQLAlchemy 2.0 Declarative Base for LUMO multi-tenant entities."""
    pass


from backend.app.models.core import (  # noqa: E402, F401
    AccountStatus,
    AuditLog,
    OAuthAccount,
    Session,
    Tenant,
    TokenPurpose,
    User,
    UserPreference,
    UserProfile,
    UserRole,
    UserSession,
    VerificationToken,
)
from backend.app.models.chat import (  # noqa: E402, F401
    Conversation,
    Message,
    MessageAttachment,
    Project,
    SharedConversation,
    Workspace,
)
from backend.app.models.rag import (  # noqa: E402, F401
    Citation,
    Document,
    DocumentChunk,
    DocumentEmbedding,
    Library,
)
from backend.app.models.ai_agents import (  # noqa: E402, F401
    AIModel,
    Agent,
    AgentRun,
    AgentTool,
    CodeSandbox,
    Memory,
    ModelProvider,
    SearchQuery,
    VoiceSession,
)
from backend.app.models.billing_ops import (  # noqa: E402, F401
    APIKey,
    Invoice,
    Subscription,
    SubscriptionPlan,
)
