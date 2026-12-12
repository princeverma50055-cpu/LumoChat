"use client";

import React, { memo, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ContinuationSeam } from "./ContinuationSeam";

const SEAM_SPLIT_RE = /<!--LUMO_PART_SEAM:(\d+)-->/g;

interface ParsedBlock {
  key: string;
  kind: "paragraph" | "code" | "seam";
  text: string;
  lang?: string;
  isUnclosedCode?: boolean;
  partNumber?: number;
}

/**
 * Splits streaming Markdown into stable blocks so completed paragraphs are memoized
 * and NEVER re-rendered or re-animated while new tokens arrive at the tail.
 */
function parseStableBlocks(raw: string): ParsedBlock[] {
  if (!raw) return [];

  const blocks: ParsedBlock[] = [];
  const segments = raw.split(SEAM_SPLIT_RE);

  let blockSeq = 0;
  for (let sIdx = 0; sIdx < segments.length; sIdx++) {
    // Odd indices are captured Part N numbers from SEAM_SPLIT_RE
    if (sIdx % 2 === 1) {
      const partNum = Number(segments[sIdx]) || 2;
      blocks.push({
        key: `seam-${partNum}-${blockSeq++}`,
        kind: "seam",
        text: "",
        partNumber: partNum,
      });
      continue;
    }

    const chunk = segments[sIdx];
    if (!chunk) continue;

    // Split on triple backticks to isolate code fences accurately
    const fenceParts = chunk.split("```");
    for (let fIdx = 0; fIdx < fenceParts.length; fIdx++) {
      const part = fenceParts[fIdx];
      if (fIdx % 2 === 1) {
        const nl = part.indexOf("\n");
        const lang = nl !== -1 ? part.slice(0, nl).trim() : "";
        const codeBody = nl !== -1 ? part.slice(nl + 1) : part;
        const isLastAndUnclosed =
          sIdx === segments.length - 1 &&
          fIdx === fenceParts.length - 1 &&
          fenceParts.length % 2 === 0;
        blocks.push({
          key: `code-${blockSeq++}`,
          kind: "code",
          lang,
          text: codeBody,
          isUnclosedCode: isLastAndUnclosed,
        });
      } else {
        const paras = part.split(/\n{2,}/);
        for (const p of paras) {
          if (!p.trim()) continue;
          blocks.push({
            key: `p-${blockSeq++}`,
            kind: "paragraph",
            text: p,
          });
        }
      }
    }
  }

  return blocks;
}

const MemoizedBlock = memo<{ block: ParsedBlock; showCaret: boolean }>(({ block, showCaret }) => {
  if (block.kind === "seam") {
    return <ContinuationSeam partNumber={block.partNumber || 2} />;
  }

  if (block.kind === "code") {
    return (
      <div
        className="lumo-stream-para"
        style={{
          margin: "10px 0",
          borderRadius: 12,
          overflow: "hidden",
          border: "1px solid rgba(148, 163, 184, 0.2)",
          background: "#060b14",
        }}
      >
        {block.lang ? (
          <div
            style={{
              padding: "4px 10px",
              fontSize: 11,
              color: "#94a3b8",
              borderBottom: "1px solid rgba(148, 163, 184, 0.14)",
              fontFamily: "ui-monospace, SFMono-Regular, Menlo, monospace",
            }}
          >
            {block.lang}
          </div>
        ) : null}
        <pre
          style={{
            margin: 0,
            padding: "10px 12px",
            overflowX: "auto",
            fontSize: 13,
            lineHeight: 1.55,
            color: "#e2e8f0",
            fontFamily: "ui-monospace, SFMono-Regular, Menlo, monospace",
          }}
        >
          <code>
            {block.text}
            {(showCaret || block.isUnclosedCode) ? (
              <span className="lumo-code-caret" aria-hidden="true" />
            ) : null}
          </code>
        </pre>
      </div>
    );
  }

  return (
    <p
      className="lumo-stream-para"
      style={{
        margin: "0 0 10px 0",
        whiteSpace: "pre-wrap",
        wordBreak: "break-word",
        lineHeight: 1.65,
      }}
    >
      {block.text}
      {showCaret ? <span className="lumo-stream-caret" aria-hidden="true" /> : null}
    </p>
  );
});

MemoizedBlock.displayName = "MemoizedBlock";

export interface IsolatedStreamingTailProps {
  content: string;
  isStreaming: boolean;
}

/**
 * 60fps requestAnimationFrame-batched streaming renderer.
 * Prevents React commit storms on mid-range Android devices when tokens arrive rapidly.
 */
export const IsolatedStreamingTail: React.FC<IsolatedStreamingTailProps> = memo(
  ({ content, isStreaming }) => {
    const [paintedContent, setPaintedContent] = useState(content);
    const latestRef = useRef(content);
    const rafRef = useRef<number | null>(null);

    useEffect(() => {
      latestRef.current = content;
      if (!isStreaming) {
        if (rafRef.current !== null) {
          cancelAnimationFrame(rafRef.current);
          rafRef.current = null;
        }
        setPaintedContent(content);
        return;
      }

      if (rafRef.current === null) {
        rafRef.current = requestAnimationFrame(() => {
          rafRef.current = null;
          setPaintedContent(latestRef.current);
        });
      }
    }, [content, isStreaming]);

    useEffect(() => {
      return () => {
        if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
      };
    }, []);

    const blocks = useMemo(() => parseStableBlocks(paintedContent), [paintedContent]);

    if (blocks.length === 0 && isStreaming) {
      return <span className="lumo-stream-caret" aria-label="Streaming response" />;
    }

    return (
      <div>
        {blocks.map((block, idx) => {
          const isTail = idx === blocks.length - 1;
          return (
            <MemoizedBlock
              key={block.key}
              block={block}
              showCaret={Boolean(isStreaming && isTail && block.kind !== "seam")}
            />
          );
        })}
      </div>
    );
  }
);

IsolatedStreamingTail.displayName = "IsolatedStreamingTail";

/**
 * Anchors scroll to bottom ONLY if the user is already near the bottom (< 88px).
 * Never hijacks scroll while the user is reading earlier paragraphs.
 */
export function useSmartAutoScroll(
  containerRef: React.RefObject<HTMLElement | null>,
  dependencyKey: string | number
) {
  const isPinnedRef = useRef(true);

  const onScroll = useCallback(() => {
    const el = containerRef.current;
    if (!el) return;
    const distanceFromBottom = el.scrollHeight - el.scrollTop - el.clientHeight;
    isPinnedRef.current = distanceFromBottom <= 88;
  }, [containerRef]);

  useEffect(() => {
    const el = containerRef.current;
    if (!el || !isPinnedRef.current) return;
    const id = requestAnimationFrame(() => {
      el.scrollTop = el.scrollHeight;
    });
    return () => cancelAnimationFrame(id);
  }, [containerRef, dependencyKey]);

  return { onScroll, isPinnedRef };
}
