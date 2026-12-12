"use client";

import React, { memo, useEffect, useRef } from "react";
import { LivingOrb } from "./LivingOrb";
import type { NeuralVoiceStatus, OrbState } from "./useNeuralVoiceEngine";
import { useReducedMotion } from "./motionPrefs";

export interface VoiceSheetProps {
  open: boolean;
  orbState: OrbState;
  voiceId: string;
  onVoiceChange: (id: string) => void;
  liveCaption: string;
  statusNotice: string | null;
  voiceStatus: NeuralVoiceStatus;
  amplitudeRef: React.RefObject<number>;
  barsRef: React.RefObject<number[]>;
  onStartListening: () => void;
  onStopListening: () => void;
  onStopSpeaking: () => void;
  onClose: () => void;
}

/**
 * Live-Voice Sheet rising with a low-mass spring (no bounce past 8%).
 * 16 waveform bars bind directly to AnalyserNode via rAF and flip speak->listen color in 120ms on barge-in.
 */
export const VoiceSheet: React.FC<VoiceSheetProps> = memo(
  ({
    open,
    orbState,
    voiceId,
    onVoiceChange,
    liveCaption,
    statusNotice,
    voiceStatus,
    amplitudeRef,
    barsRef,
    onStartListening,
    onStopListening,
    onStopSpeaking,
    onClose,
  }) => {
    const reducedMotion = useReducedMotion();
    const barElsRef = useRef<Array<HTMLSpanElement | null>>([]);

    useEffect(() => {
      if (!open || reducedMotion) return;
      let rafId = 0;

      const animateBars = () => {
        const values = barsRef.current || [];
        for (let i = 0; i < 16; i++) {
          const el = barElsRef.current[i];
          if (el) {
            const v = Math.max(0.1, Math.min(1, values[i] ?? 0.1));
            el.style.transform = `scaleY(${v.toFixed(3)})`;
          }
        }
        rafId = requestAnimationFrame(animateBars);
      };

      rafId = requestAnimationFrame(animateBars);
      return () => cancelAnimationFrame(rafId);
    }, [barsRef, open, reducedMotion]);

    if (!open) return null;

    const stateLabel =
      orbState === "listening"
        ? "Listening… speak naturally (barge-in active)"
        : orbState === "speaking"
          ? "Speaking neural Hindi/Hinglish MP3… interrupt anytime"
          : orbState === "thinking"
            ? "Thinking…"
            : orbState === "error"
              ? "Voice unavailable"
              : "Tap the orb to talk";

    return (
      <div className="lumo-voice-sheet-backdrop" role="dialog" aria-modal="true" aria-label="LUMO Live Voice">
        <div className="lumo-voice-sheet">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
            <strong style={{ fontSize: 13.5, color: "#f8fafc" }}>🎙️ LUMO Live Voice</strong>
            <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
              <select
                value={voiceId}
                onChange={(e) => onVoiceChange(e.target.value)}
                aria-label="Select Hindi or Hinglish neural voice"
                style={{
                  padding: "4px 8px",
                  borderRadius: 8,
                  background: "rgba(15, 23, 42, 0.9)",
                  border: "1px solid rgba(148, 163, 184, 0.3)",
                  color: "#e2e8f0",
                  fontSize: 11.5,
                }}
              >
                {voiceStatus.voices.map((v) => (
                  <option key={v.id} value={v.id}>
                    {v.label}
                  </option>
                ))}
              </select>
              <button
                type="button"
                onClick={onClose}
                style={{
                  background: "rgba(30, 41, 59, 0.8)",
                  border: "1px solid rgba(148, 163, 184, 0.3)",
                  borderRadius: 8,
                  color: "#e2e8f0",
                  padding: "4px 9px",
                  fontSize: 12,
                  cursor: "pointer",
                }}
              >
                Close
              </button>
            </div>
          </div>

          <div style={{ display: "flex", flexDirection: "column", alignItems: "center", gap: 14, padding: "18px 8px 10px" }}>
            <LivingOrb
              state={orbState}
              amplitudeRef={amplitudeRef}
              size={84}
              onClick={() => {
                if (orbState === "listening") onStopListening();
                else if (orbState === "speaking") onStopSpeaking();
                else onStartListening();
              }}
            />

            <div className="lumo-wave-bars" data-wave-mode={orbState} aria-hidden="true">
              {Array.from({ length: 16 }).map((_, idx) => (
                <span
                  key={idx}
                  ref={(el) => {
                    barElsRef.current[idx] = el;
                  }}
                  className="lumo-wave-bar"
                />
              ))}
            </div>

            <div style={{ fontSize: 12.5, color: "#cbd5e1", textAlign: "center" }}>{stateLabel}</div>

            {liveCaption ? (
              <div
                style={{
                  width: "100%",
                  padding: "8px 10px",
                  borderRadius: 10,
                  background: "rgba(2, 6, 23, 0.58)",
                  border: "1px solid rgba(96, 165, 250, 0.25)",
                  color: "#f8fafc",
                  fontSize: 13,
                  textAlign: "center",
                }}
              >
                “{liveCaption}”
              </div>
            ) : null}

            {statusNotice ? (
              <div style={{ fontSize: 11.5, color: "#fde68a", textAlign: "center" }}>{statusNotice}</div>
            ) : null}

            <div style={{ display: "flex", gap: 8, flexWrap: "wrap", justifyContent: "center" }}>
              <button
                type="button"
                className="lumo-btn-confirm"
                onClick={() => (orbState === "listening" ? onStopListening() : onStartListening())}
              >
                {orbState === "listening" ? "Stop & Send" : "Tap to Speak"}
              </button>
              {orbState === "speaking" ? (
                <button type="button" className="lumo-btn-cancel" onClick={onStopSpeaking}>
                  Interrupt
                </button>
              ) : null}
            </div>
          </div>
        </div>
      </div>
    );
  }
);

VoiceSheet.displayName = "VoiceSheet";
