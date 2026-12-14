export interface SseEvent {
  event: string;
  data: string;
  id?: string;
}

export interface ConsumeSseOptions {
  /** Max silence between chunks before triggering stall recovery (default: 18000ms) */
  stallTimeoutMs?: number;
  /** Optional callback fired if stream stalls */
  onStall?: () => void;
  /** Optional callback for every raw chunk received (useful for liveness telemetry) */
  onHeartbeat?: () => void;
}

/**
 * Bulletproof SSE parser engineered for mobile networks, Render/Vercel proxies,
 * and multi-provider LLM streams. Handles split UTF-8 characters, CRLF/LF lines,
 * multi-line `data:` payloads, and idle stream stalls without freezing UI state.
 */
export async function consumeSseStream(
  stream: ReadableStream<Uint8Array>,
  onEvent: (ev: SseEvent) => void,
  signal?: AbortSignal,
  options: ConsumeSseOptions = {}
): Promise<void> {
  const { stallTimeoutMs = 18_000, onStall, onHeartbeat } = options;
  const reader = stream.getReader();
  const decoder = new TextDecoder("utf-8");

  let buffer = "";
  let currentEvent = "message";
  let currentData: string[] = [];
  let currentId: string | undefined;
  let stallTimer: ReturnType<typeof setTimeout> | null = null;
  let stalled = false;

  const clearWatchdog = () => {
    if (stallTimer) {
      clearTimeout(stallTimer);
      stallTimer = null;
    }
  };

  const resetWatchdog = () => {
    clearWatchdog();
    if (stallTimeoutMs <= 0) return;
    stallTimer = setTimeout(() => {
      stalled = true;
      onStall?.();
      try {
        void reader.cancel("SSE stream stalled");
      } catch {
        // Ignore cancel errors
      }
    }, stallTimeoutMs);
  };

  const dispatchIfPending = () => {
    if (currentData.length === 0) return;
    const payload = currentData.join("\n");
    const ev: SseEvent = {
      event: currentEvent || "message",
      data: payload,
      ...(currentId ? { id: currentId } : {}),
    };
    currentEvent = "message";
    currentData = [];
    currentId = undefined;
    onEvent(ev);
  };

  const processLine = (rawLine: string) => {
    const line = rawLine.endsWith("\r") ? rawLine.slice(0, -1) : rawLine;
    if (line === "") {
      dispatchIfPending();
      return;
    }
    if (line.startsWith(":")) {
      // SSE comment / keep-alive ping
      onHeartbeat?.();
      return;
    }
    const colonIdx = line.indexOf(":");
    let field = line;
    let value = "";
    if (colonIdx !== -1) {
      field = line.slice(0, colonIdx);
      value = line.slice(colonIdx + 1);
      if (value.startsWith(" ")) value = value.slice(1);
    }

    if (field === "event") {
      currentEvent = value || "message";
    } else if (field === "data") {
      currentData.push(value);
    } else if (field === "id") {
      currentId = value;
    }
  };

  const onAbort = () => {
    clearWatchdog();
    try {
      void reader.cancel("Aborted");
    } catch {
      // Ignore
    }
  };

  if (signal) {
    if (signal.aborted) {
      onAbort();
      return;
    }
    signal.addEventListener("abort", onAbort, { once: true });
  }

  try {
    resetWatchdog();
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      if (signal?.aborted || stalled) break;

      resetWatchdog();
      onHeartbeat?.();

      buffer += decoder.decode(value, { stream: true });

      let newlineIdx = buffer.indexOf("\n");
      while (newlineIdx !== -1) {
        const line = buffer.slice(0, newlineIdx);
        buffer = buffer.slice(newlineIdx + 1);
        processLine(line);
        newlineIdx = buffer.indexOf("\n");
      }
    }

    // Flush trailing UTF-8 bytes and final buffered line
    buffer += decoder.decode();
    if (buffer.length > 0) {
      const trailingLines = buffer.split("\n");
      for (const l of trailingLines) {
        if (l.trim().length > 0) processLine(l);
      }
    }
    dispatchIfPending();

    if (stalled) {
      onEvent({
        event: "stall",
        data: JSON.stringify({
          error: "Stream paused due to network/model delay. Tap Continue or retry.",
        }),
      });
    }
  } finally {
    clearWatchdog();
    if (signal) signal.removeEventListener("abort", onAbort);
    try {
      reader.releaseLock();
    } catch {
      // Ignore
    }
  }
}
