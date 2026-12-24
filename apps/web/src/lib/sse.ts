export interface SseEvent {
  event: string;
  data: string;
  id?: string;
}

export interface ConsumeSseOptions {
  /** Optional AbortSignal to cancel the stream */
  signal?: AbortSignal;
  /** Max silence before the very first chunk/event arrives (default: falls back to idle/stall timeout) */
  firstEventTimeoutMs?: number;
  /** Max silence between subsequent chunks (alias/override for stallTimeoutMs) */
  idleTimeoutMs?: number;
  /** Max silence between chunks before triggering stall recovery (default: 18000ms) */
  stallTimeoutMs?: number;
  /** Optional callback fired when either first-event or idle timeout triggers */
  onTimeout?: (kind: "first_event" | "idle") => void;
  /** Optional callback fired if stream stalls */
  onStall?: () => void;
  /** Optional callback for every raw chunk or keep-alive ping received */
  onHeartbeat?: () => void;
}

function isAbortSignal(
  value: AbortSignal | ConsumeSseOptions | undefined
): value is AbortSignal {
  return (
    typeof value === "object" &&
    value !== null &&
    "aborted" in value &&
    typeof (value as AbortSignal).addEventListener === "function"
  );
}

/**
 * Bulletproof SSE parser engineered for mobile networks, Render/Vercel proxies,
 * and self-hosted LLM streams. Handles split UTF-8 characters, CRLF/LF lines,
 * multi-line `data:` payloads, cold-start first-event timeouts, and idle stalls
 * without freezing UI state.
 *
 * Accepts either:
 *   - `consumeSseStream(body, onEvent, abortSignal, options)`
 *   - `consumeSseStream(body, onEvent, { signal, firstEventTimeoutMs, idleTimeoutMs, onTimeout })`
 */
export async function consumeSseStream(
  stream: ReadableStream<Uint8Array>,
  onEvent: (ev: SseEvent) => void,
  signalOrOptions?: AbortSignal | ConsumeSseOptions,
  options: ConsumeSseOptions = {}
): Promise<void> {
  const resolvedOptions: ConsumeSseOptions = isAbortSignal(signalOrOptions)
    ? { ...options, signal: signalOrOptions }
    : { ...(signalOrOptions ?? {}), ...options };

  const {
    signal,
    stallTimeoutMs = 18_000,
    firstEventTimeoutMs,
    idleTimeoutMs,
    onTimeout,
    onStall,
    onHeartbeat,
  } = resolvedOptions;

  const effectiveIdleTimeoutMs = idleTimeoutMs ?? stallTimeoutMs;
  const effectiveFirstTimeoutMs = firstEventTimeoutMs ?? effectiveIdleTimeoutMs;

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

  const resetWatchdog = (isInitial: boolean) => {
    clearWatchdog();
    const timeoutMs = isInitial ? effectiveFirstTimeoutMs : effectiveIdleTimeoutMs;
    if (timeoutMs <= 0) return;
    stallTimer = setTimeout(() => {
      stalled = true;
      onTimeout?.(isInitial ? "first_event" : "idle");
      onStall?.();
      try {
        void reader.cancel("SSE stream stalled");
      } catch {
        // Ignore cancel errors
      }
    }, timeoutMs);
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
    resetWatchdog(true);
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      if (signal?.aborted || stalled) break;

      resetWatchdog(false);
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

    if (stalled && !signal?.aborted) {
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
