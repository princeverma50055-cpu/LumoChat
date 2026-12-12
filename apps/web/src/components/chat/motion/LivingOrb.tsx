"use client";

import React, { memo, useEffect, useRef } from "react";
import type { OrbState } from "./useNeuralVoiceEngine";
import { useReducedMotion } from "./motionPrefs";

export interface LivingOrbProps {
  state: OrbState;
  amplitudeRef: React.RefObject<number>;
  size?: number;
  onClick?: () => void;
  title?: string;
}

/**
 * 4-State Living Orb driven by real audio amplitude via light requestAnimationFrame:
 * - Idle: 6s slow breath (1 -> 1.04, soft indigo glow)
 * - Listening: ring reacts to real mic RMS level
 * - Thinking: orbiting particles speed up, core shifts amber
 * - Speaking: core scale tracks real MP3 amplitude
 * - Error: one red pulse, then back to idle
 * Does NOT restart animations on SSE tokens. Respects reduced_motion strictly.
 */
export const LivingOrb: React.FC<LivingOrbProps> = memo(
  ({ state, amplitudeRef, size = 44, onClick, title }) => {
    const reducedMotion = useReducedMotion();
    const coreRef = useRef<HTMLDivElement | null>(null);
    const ringRef = useRef<HTMLDivElement | null>(null);

    useEffect(() => {
      if (reducedMotion) return;
      let rafId = 0;

      const tick = () => {
        const amp = Math.max(0, Math.min(1, amplitudeRef.current || 0));
        if (coreRef.current && ringRef.current) {
          if (state === "speaking") {
            const sc = 1 + amp * 0.24;
            coreRef.current.style.transform = `scale3d(${sc.toFixed(3)}, ${sc.toFixed(3)}, 1)`;
            ringRef.current.style.transform = `scale3d(${(1 + amp * 0.34).toFixed(3)}, ${(1 + amp * 0.34).toFixed(3)}, 1)`;
          } else if (state === "listening") {
            const ringSc = 1 + amp * 0.42;
            coreRef.current.style.transform = "scale3d(1, 1, 1)";
            ringRef.current.style.transform = `scale3d(${ringSc.toFixed(3)}, ${ringSc.toFixed(3)}, 1)`;
          } else {
            coreRef.current.style.transform = "";
            ringRef.current.style.transform = "";
          }
        }
        rafId = requestAnimationFrame(tick);
      };

      if (state === "listening" || state === "speaking") {
        rafId = requestAnimationFrame(tick);
      }
      return () => {
        if (rafId) cancelAnimationFrame(rafId);
      };
    }, [amplitudeRef, reducedMotion, state]);

    return (
      <button
        type="button"
        onClick={onClick}
        className="lumo-living-orb"
        data-orb-state={state}
        style={{ width: size, height: size }}
        aria-label={title || `LUMO voice orb (${state})`}
        title={title || `LUMO Voice (${state})`}
      >
        <div ref={ringRef} className="lumo-orb-ring" aria-hidden="true" />
        <div ref={coreRef} className="lumo-orb-core" aria-hidden="true" />
        <span className="lumo-orb-orbit" aria-hidden="true">
          <span className="lumo-orb-particle p1" />
          <span className="lumo-orb-particle p2" />
        </span>
      </button>
    );
  }
);

LivingOrb.displayName = "LivingOrb";
