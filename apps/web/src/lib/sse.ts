export interface ParsedSseEvent {
  event: string;
  data: string;
}

export interface ConsumeSseOptions {
  signal?: AbortSignal;
  onHeartbeat?: () => void;
}

/**
 * Incremental Server-Sent Events (SSE) parser with carry-over line buffering.
 * - Joins multi-line `data:` frames cleanly with `\n`
 * - Ignores SSE comment heartbeats (`: ping`) while notifying `onHeartbeat`
 * - Resets event names properly on every blank delimiter line
 * - Flushes any trailing buffered event when the stream ends
 */
export async function consumeSseStream(
  body: ReadableStream<Uint8Array>,
  onEvent: (evt: ParsedSseEvent) => void,
  signalOrOptions?: AbortSignal | ConsumeSseOptions
): Promise<number> {
  const signal =
    signalOrOptions && "aborted" in signalOrOptions
      ? signalOrOptions
      : (signalOrOptions as ConsumeSseOptions | undefined)?.signal;
  const onHeartbeat =
    signalOrOptions && !("aborted" in signalOrOptions)
      ? (signalOrOptions as ConsumeSseOptions).onHeartbeat
      : undefined;

  const reader = body.getReader();
  const decoder = new TextDecoder();
  let carry = "";
  let currentEvent = "message";
  let dataLines: string[] = [];
  let emittedCount = 0;

  const flushEvent = () => {
    if (dataLines.length > 0) {
      const payload = dataLines.join("\n");
      emittedCount += 1;
      onEvent({ event: currentEvent, data: payload });
    }
    currentEvent = "message";
    dataLines = [];
  };

  try {
    while (true) {
      if (signal?.aborted) break;
      const { value, done } = await reader.read();
      if (done) break;

      carry += decoder.decode(value, { stream: true });
      const lines = carry.split(/\r?\n/);
      carry = lines.pop() ?? "";

      for (const line of lines) {
        if (line === "") {
          flushEvent();
          continue;
        }
        if (line.startsWith(":")) {
          onHeartbeat?.();
          continue;
        }
        if (line.startsWith("event:")) {
          currentEvent = line.slice(6).trim() || "message";
        } else if (line.startsWith("data:")) {
          dataLines.push(line.slice(5).trimStart());
        }
      }
    }

    // Flush final decoder bytes and trailing buffered line
    carry += decoder.decode();
    if (carry.trim().length > 0) {
      for (const tailLine of carry.split(/\r?\n/)) {
        if (tailLine.startsWith(":")) {
          onHeartbeat?.();
        } else if (tailLine.startsWith("event:")) {
          currentEvent = tailLine.slice(6).trim() || "message";
        } else if (tailLine.startsWith("data:")) {
          dataLines.push(tailLine.slice(5).trimStart());
        }
      }
    }
    flushEvent();
  } finally {
    try {
      if (signal?.aborted) {
        await reader.cancel().catch(() => {});
      }
    } finally {
      reader.releaseLock();
    }
  }

  return emittedCount;
}
