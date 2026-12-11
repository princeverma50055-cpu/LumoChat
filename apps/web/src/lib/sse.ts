export interface ParsedSseEvent {
  event: string;
  data: string;
}

export interface ConsumeSseOptions {
  signal?: AbortSignal;
  onHeartbeat?: () => void;
  firstEventTimeoutMs?: number;
  idleTimeoutMs?: number;
  onTimeout?: () => void;
}

/**
 * Incremental SSE parser with carry-over line buffering and built-in stall watchdog.
 * Detects silent mid-stream hangs (even when `: ping` heartbeats keep arriving)
 * so the caller can seamlessly auto-continue instead of freezing on the Stop button.
 */
export async function consumeSseStream(
  body: ReadableStream<Uint8Array>,
  onEvent: (evt: ParsedSseEvent) => void,
  signalOrOptions?: AbortSignal | ConsumeSseOptions
): Promise<number> {
  const isBareSignal = Boolean(signalOrOptions && "aborted" in signalOrOptions);
  const opts: ConsumeSseOptions = isBareSignal
    ? { signal: signalOrOptions as AbortSignal }
    : ((signalOrOptions as ConsumeSseOptions | undefined) ?? {});

  const signal = opts.signal;
  const onHeartbeat = opts.onHeartbeat;
  const firstEventTimeoutMs = opts.firstEventTimeoutMs ?? 55_000;
  const idleTimeoutMs = opts.idleTimeoutMs ?? 22_000;

  const reader = body.getReader();
  const decoder = new TextDecoder();
  let carry = "";
  let currentEvent = "message";
  let dataLines: string[] = [];
  let emittedCount = 0;
  let lastDataAt = Date.now();
  let timedOut = false;

  const flushEvent = () => {
    if (dataLines.length > 0) {
      const payload = dataLines.join("\n");
      emittedCount += 1;
      lastDataAt = Date.now();
      onEvent({ event: currentEvent, data: payload });
    }
    currentEvent = "message";
    dataLines = [];
  };

  try {
    while (true) {
      if (signal?.aborted) break;

      const budgetMs = emittedCount === 0 ? firstEventTimeoutMs : idleTimeoutMs;
      const remainingMs = Math.max(250, budgetMs - (Date.now() - lastDataAt));

      let timerId: ReturnType<typeof setTimeout> | null = null;
      const readResult = await Promise.race([
        reader.read(),
        new Promise<{ value: undefined; done: true; __timeout: true }>((resolve) => {
          timerId = setTimeout(() => resolve({ value: undefined, done: true, __timeout: true }), remainingMs);
        }),
      ]);
      if (timerId !== null) clearTimeout(timerId);

      if ("__timeout" in readResult) {
        timedOut = true;
        opts.onTimeout?.();
        break;
      }

      const { value, done } = readResult;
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

      // Guard against infinite `: ping` loops with zero real data
      const activeBudget = emittedCount === 0 ? firstEventTimeoutMs : idleTimeoutMs;
      if (Date.now() - lastDataAt >= activeBudget) {
        timedOut = true;
        opts.onTimeout?.();
        break;
      }
    }

    if (!timedOut) {
      carry += decoder.decode();
      if (carry.trim().length > 0) {
        for (const tailLine of carry.split(/\r?\n/)) {
          if (tailLine.startsWith(":")) onHeartbeat?.();
          else if (tailLine.startsWith("event:")) currentEvent = tailLine.slice(6).trim() || "message";
          else if (tailLine.startsWith("data:")) dataLines.push(tailLine.slice(5).trimStart());
        }
      }
      flushEvent();
    }
  } finally {
    try {
      if (signal?.aborted || timedOut) {
        await reader.cancel().catch(() => {});
      }
    } finally {
      reader.releaseLock();
    }
  }

  return emittedCount;
}
