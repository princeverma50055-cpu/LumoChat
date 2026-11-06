import React from "react";
import { ChatMessageNode } from "../../hooks/useLumoChat";

interface BranchSelectorProps {
  currentMessage: ChatMessageNode;
  siblings: ChatMessageNode[];
  onSelectBranch: (messageId: string) => void;
}

export const BranchSelector: React.FC<BranchSelectorProps> = ({
  currentMessage,
  siblings,
  onSelectBranch,
}) => {
  if (siblings.length <= 1) return null;

  const currentIndex = siblings.findIndex((m) => m.id === currentMessage.id);
  const canGoPrev = currentIndex > 0;
  const canGoNext = currentIndex < siblings.length - 1;

  return (
    <div
      className="inline-flex items-center gap-1.5 rounded-md border border-zinc-800 bg-zinc-900/80 px-2 py-0.5 text-xs text-zinc-400"
      aria-label="Conversation branch selector"
    >
      <button
        type="button"
        disabled={!canGoPrev}
        onClick={() => { const prev = siblings[currentIndex - 1]; if (canGoPrev && prev) onSelectBranch(prev.id); }}
        className="px-1 hover:text-white disabled:opacity-30"
        title="Previous branch"
      >
        &larr;
      </button>
      <span className="font-mono text-[11px] text-zinc-300">
        {currentIndex + 1} / {siblings.length}
      </span>
      <button
        type="button"
        disabled={!canGoNext}
        onClick={() => { const next = siblings[currentIndex + 1]; if (canGoNext && next) onSelectBranch(next.id); }}
        className="px-1 hover:text-white disabled:opacity-30"
        title="Next branch"
      >
        &rarr;
      </button>
    </div>
  );
};
