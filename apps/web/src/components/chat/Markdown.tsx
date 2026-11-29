"use client";

import React, { useMemo } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import rehypeKatex from "rehype-katex";
import rehypeSanitize, { defaultSchema } from "rehype-sanitize";
import { CodeBlock } from "./CodeBlock";

const SAFE_IMAGE_RE = /^(https:\/\/|\/|data:image\/(?:png|jpeg|jpg|webp);base64,)/i;

const sanitizeSchema = {
  ...defaultSchema,
  attributes: {
    ...defaultSchema.attributes,
    code: [...(defaultSchema.attributes?.code || []), "className"],
    span: [...(defaultSchema.attributes?.span || []), "className", "style"],
    div: [...(defaultSchema.attributes?.div || []), "className", "style"],
  },
};

export interface MarkdownProps {
  content: string;
  isStreaming?: boolean;
  onToast?: (msg: string) => void;
}

const MarkdownBlock: React.FC<{
  block: string;
  isStreaming?: boolean;
  onToast?: (msg: string) => void;
}> = React.memo(({ block, isStreaming, onToast }) => {
  return (
    <ReactMarkdown
      remarkPlugins={[remarkGfm, remarkMath]}
      rehypePlugins={[rehypeKatex, [rehypeSanitize, sanitizeSchema]]}
      components={{
        code({ className, children, ...props }) {
          const match = /language-([a-zA-Z0-9_+-]+)/.exec(className || "");
          const rawCode = String(children).replace(/\n$/, "");
          const isBlock = Boolean(match) || rawCode.includes("\n");

          if (isBlock) {
            return (
              <CodeBlock
                language={match ? match[1] : "text"}
                code={rawCode}
                isStreaming={isStreaming}
                onToast={onToast}
              />
            );
          }

          return (
            <code
              {...props}
              style={{
                background: "rgba(249, 115, 22, 0.12)",
                border: "1px solid rgba(249, 115, 22, 0.25)",
                borderRadius: 5,
                padding: "1px 5px",
                fontSize: "0.88em",
              }}
            >
              {children}
            </code>
          );
        },
        a({ href, children }) {
          const safeHref =
            href && (href.startsWith("https://") || href.startsWith("http://") || href.startsWith("/"))
              ? href
              : "#";
          return (
            <a
              href={safeHref}
              target="_blank"
              rel="noopener noreferrer"
              style={{ color: "#F97316", textDecoration: "underline" }}
            >
              {children}
            </a>
          );
        },
        img({ src, alt }) {
          if (!src || !SAFE_IMAGE_RE.test(src)) {
            return <span style={{ color: "#94a3b8", fontSize: 12 }}>[Blocked image source]</span>;
          }
          return (
            <img
              src={src}
              alt={alt || "LUMO generated image"}
              loading="lazy"
              style={{
                maxWidth: "100%",
                maxHeight: 420,
                borderRadius: 12,
                margin: "10px 0",
                border: "1px solid rgba(255,255,255,0.12)",
              }}
            />
          );
        },
        table({ children }) {
          return (
            <div
              style={{
                width: "100%",
                overflowX: "auto",
                margin: "10px 0",
                border: "1px solid rgba(255,255,255,0.12)",
                borderRadius: 10,
              }}
            >
              <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 14 }}>
                {children}
              </table>
            </div>
          );
        },
        th({ children }) {
          return (
            <th
              style={{
                padding: "8px 10px",
                background: "rgba(255,255,255,0.05)",
                borderBottom: "1px solid rgba(255,255,255,0.12)",
                textAlign: "left",
              }}
            >
              {children}
            </th>
          );
        },
        td({ children }) {
          return (
            <td
              style={{
                padding: "8px 10px",
                borderBottom: "1px solid rgba(255,255,255,0.08)",
              }}
            >
              {children}
            </td>
          );
        },
      }}
    >
      {block}
    </ReactMarkdown>
  );
});

MarkdownBlock.displayName = "MarkdownBlock";

/**
 * Splits Markdown into top-level blocks outside fenced code blocks so completed
 * paragraphs stay memoized during live token streaming.
 */
function splitStableBlocks(markdown: string): string[] {
  const blocks: string[] = [];
  const lines = markdown.split("\n");
  let current: string[] = [];
  let inFence = false;

  for (const line of lines) {
    if (line.trim().startsWith("```")) {
      inFence = !inFence;
      current.push(line);
      continue;
    }
    if (!inFence && line.trim() === "" && current.length > 0) {
      blocks.push(current.join("\n"));
      current = [];
      continue;
    }
    current.push(line);
  }
  if (current.length > 0) {
    blocks.push(current.join("\n"));
  }
  return blocks;
}

export const Markdown: React.FC<MarkdownProps> = ({ content, isStreaming = false, onToast }) => {
  const blocks = useMemo(() => splitStableBlocks(content || ""), [content]);

  return (
    <div style={{ fontSize: 15.5, lineHeight: 1.68, wordBreak: "break-word" }}>
      {blocks.map((blk, idx) => (
        <MarkdownBlock && - 1} block="{blk}" blocks.length idx="==" isStreaming="{isStreaming" key="{idx}" onToast="{onToast}"/>
      ))}
    </div>
  );
};
