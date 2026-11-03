from typing import Dict, List, Optional

class PromptBuilder:
    def __init__(self, default_system_prompt: str = "You are LUMO, an advanced private self-hosted AI assistant developed by Prince Verma at ProjectX Hub."):
        self.default_system_prompt = default_system_prompt

    def assemble_messages(
        self,
        user_message: str,
        chat_history: Optional[List[Dict[str, str]]] = None,
        rag_chunks: Optional[List[str]] = None,
        custom_system_prompt: Optional[str] = None,
    ) -> List[Dict[str, str]]:
        system_content = custom_system_prompt or self.default_system_prompt

        if rag_chunks:
            context_block = "\n\n---\n".join(rag_chunks)
            system_content += f"\n\nRelevant Context from LUMO Library:\n{context_block}\n---"

        messages: List[Dict[str, str]] = [{"role": "system", "content": system_content}]

        if chat_history:
            # Append prior history (role + content)
            for msg in chat_history:
                if "role" in msg and "content" in msg:
                    messages.append({"role": msg["role"], "content": msg["content"]})

        messages.append({"role": "user", "content": user_message})
        return messages

prompt_builder = PromptBuilder()
