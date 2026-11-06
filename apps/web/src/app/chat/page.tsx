"use client";
import React, { useEffect, useState } from "react";
import { lumoFetch } from "@lumo/api-client";
import { LumoChatWorkspace } from "@/components/chat/LumoChatWorkspace";

export default function ChatPage() {
  const [conversationId, setConversationId] = useState<string>(() =>
    typeof crypto !== "undefined" && crypto.randomUUID
      ? crypto.randomUUID()
      : "00000000-0000-0000-0000-000000000101"
  );

  useEffect(() => {
    let active = true;
    lumoFetch("/api/v1/chat/conversations", { method: "GET" })
      .then((r) => (r.ok ? r.json() : null))
      .then((list) => {
        if (active && Array.isArray(list) && list[0]?.id) {
          setConversationId(String(list[0].id));
        }
      })
      .catch(() => {});
    return () => {
      active = false;
    };
  }, []);

  return <LumoChatWorkspace conversationId={conversationId} />;
}
