export interface ParsedSseEvent {
  event: string;
  data: string;
}

/**
 * Incremental Server-Sent Events (SSE) parser with carry-over line buffering.
 * Prevents corrupted JSON when a single `data:` line is split across network chunks.
 */
export async function consumeSseStream(
  body: ReadableStream<Uint8Array>,
  onEvent: (evt: ParsedSseEvent) => void,
  signal?: AbortSignal
): Promise<void> {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let carry = "";
  let currentEvent = "message";
  let dataLines: string[] = [];

  const flushEvent = () => {
    if (dataLines.length === 0) return;
    const payload = dataLines.join("\n");
    onEvent({ event: currentEvent, data: payload });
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
        if (line.startsWith(":")) continue;
        if (line.startsWith("event:")) {
          currentEvent = line.slice(6).trim() || "message";
        } else if (line.startsWith("data:")) {
          dataLines.push(line.slice(5).trimStart());
        }
      }
    }

    if (carry.startsWith("data:")) {
      dataLines.push(carry.slice(5).trimStart());
    }
    flushEvent();
  } finally {
    reader.releaseLock();
  }
}
