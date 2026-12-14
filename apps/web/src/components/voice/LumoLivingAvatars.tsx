"use client";

import React, { useEffect, useState } from "react";

export type AvatarId = "panda" | "baby" | "boy" | "man" | "girl";

export type AvatarOrbState =
  | "idle"
  | "listening"
  | "processing"
  | "speaking"
  | "paused"
  | "error";

export type AvatarEmotion =
  | "Conversational"
  | "Frustrated"
  | "Stressed"
  | "Excited"
  | "Urgent"
  | "Curious";

export interface AvatarProfile {
  id: AvatarId;
  name: string;
  title: string;
  tagline: string;
  badgeEmoji: string;
  accentFrom: string;
  accentTo: string;
  glowRgba: string;
  defaultGender: "male" | "female";
  defaultPitch: number;
  defaultRate: number;
  personaPrompt: string;
}

export const AVATAR_PROFILES: AvatarProfile[] = [
  {
    id: "panda",
    name: "Mochi",
    title: "Baby Panda",
    tagline: "Sweet, playful & explains clearly",
    badgeEmoji: "🐼",
    accentFrom: "#38bdf8",
    accentTo: "#818cf8",
    glowRgba: "rgba(56, 189, 248, 0.42)",
    defaultGender: "female",
    defaultPitch: 1.18,
    defaultRate: 1.02,
    personaPrompt:
      "You are Mochi, an adorable, warm, super-smart baby panda AI companion. Speak sweetly, clearly, and enthusiastically in natural Hinglish or English, explaining things simply like a lovable buddy.",
  },
  {
    id: "baby",
    name: "Leo",
    title: "Cartoon Baby",
    tagline: "Cheerful, cute & joyful buddy",
    badgeEmoji: "👶",
    accentFrom: "#fb7185",
    accentTo: "#fbbf24",
    glowRgba: "rgba(251, 113, 133, 0.42)",
    defaultGender: "female",
    defaultPitch: 1.24,
    defaultRate: 1.04,
    personaPrompt:
      "You are Leo, a joyful, bright, super-cute cartoon baby companion. Keep replies cheerful, friendly, simple, and full of warmth.",
  },
  {
    id: "boy",
    name: "Aarav",
    title: "Cartoon Boy",
    tagline: "Energetic tech & coding bro",
    badgeEmoji: "👦",
    accentFrom: "#3b82f6",
    accentTo: "#06b6d4",
    glowRgba: "rgba(59, 130, 246, 0.45)",
    defaultGender: "male",
    defaultPitch: 1.04,
    defaultRate: 1.05,
    personaPrompt:
      "You are Aarav, an energetic, sharp Indian cartoon teen tech buddy. Explain ideas fast, clearly, and with cool confidence in natural Hinglish.",
  },
  {
    id: "man",
    name: "Kabir",
    title: "Smart Pro",
    tagline: "Calm, realistic & executive",
    badgeEmoji: "👨",
    accentFrom: "#6366f1",
    accentTo: "#10b981",
    glowRgba: "rgba(16, 185, 129, 0.4)",
    defaultGender: "male",
    defaultPitch: 0.94,
    defaultRate: 1.0,
    personaPrompt:
      "You are Kabir, a calm, wise, realistic human-like mentor. Speak thoughtfully, empathetically, and crisply with genuine depth.",
  },
  {
    id: "girl",
    name: "Meera",
    title: "Cartoon Girl",
    tagline: "Warm, empathetic & expressive",
    badgeEmoji: "👧",
    accentFrom: "#c084fc",
    accentTo: "#f472b6",
    glowRgba: "rgba(192, 132, 252, 0.44)",
    defaultGender: "female",
    defaultPitch: 1.08,
    defaultRate: 1.01,
    personaPrompt:
      "You are Meera, a warm, articulate, emotionally intelligent companion. Understand feelings deeply and reply naturally like a caring friend.",
  },
];

export function getAvatarProfile(id: AvatarId): AvatarProfile {
  return AVATAR_PROFILES.find((p) => p.id === id) || AVATAR_PROFILES[0];
}

interface LumoLivingAvatarProps {
  avatarId: AvatarId;
  state: AvatarOrbState;
  emotion?: AvatarEmotion;
  /** 0..1 live lip-sync openness */
  lipSyncLevel?: number;
  /** 0..1 audio energy for aura & headphones */
  energyLevel?: number;
  size?: number;
  /** Unique suffix to avoid SVG gradient ID collisions */
  uid?: string;
  interactive?: boolean;
  onTap?: () => void;
}

export function LumoLivingAvatar({
  avatarId,
  state,
  emotion = "Conversational",
  lipSyncLevel = 0,
  energyLevel = 0,
  size = 210,
  uid = "hero",
  interactive = true,
  onTap,
}: LumoLivingAvatarProps) {
  const [blinking, setBlinking] = useState(false);
  const [giggleBounce, setGiggleBounce] = useState(false);

  // Natural autonomous eye blinking
  useEffect(() => {
    let alive = true;
    let t1: ReturnType<typeof setTimeout> | null = null;
    let t2: ReturnType<typeof setTimeout> | null = null;

    const scheduleBlink = () => {
      const wait = 2400 + Math.random() * 2800;
      t1 = setTimeout(() => {
        if (!alive) return;
        setBlinking(true);
        t2 = setTimeout(() => {
          if (!alive) return;
          setBlinking(false);
          scheduleBlink();
        }, 145);
      }, wait);
    };
    scheduleBlink();

    return () => {
      alive = false;
      if (t1) clearTimeout(t1);
      if (t2) clearTimeout(t2);
    };
  }, []);

  const profile = getAvatarProfile(avatarId);
  const mouthOpen =
    state === "speaking" ? Math.max(0.18, Math.min(1, lipSyncLevel)) : 0;
  const isListening = state === "listening";
  const isThinking = state === "processing";
  const isSpeaking = state === "speaking";
  const isExcited = emotion === "Excited" || giggleBounce;
  const isEmpathetic = emotion === "Stressed" || emotion === "Frustrated";

  const auraColor =
    isListening
      ? "rgba(34, 211, 238, 0.55)"
      : isSpeaking
      ? "rgba(52, 211, 153, 0.58)"
      : isThinking
      ? "rgba(192, 132, 252, 0.55)"
      : state === "error"
      ? "rgba(248, 113, 113, 0.5)"
      : profile.glowRgba;

  const scale = giggleBounce
    ? 1.07
    : isSpeaking
    ? 1 + mouthOpen * 0.045
    : isListening
    ? 1 + Math.min(0.06, energyLevel * 0.08)
    : 1;

  const headTilt = isListening
    ? "rotate(-2.5deg)"
    : isThinking
    ? "rotate(3deg)"
    : giggleBounce
    ? "rotate(-4deg)"
    : "rotate(0deg)";

  const handleClick = () => {
    if (!interactive) return;
    setGiggleBounce(true);
    setTimeout(() => setGiggleBounce(false), 320);
    onTap?.();
  };

  // Dynamic mouth height & width for smooth lip-sync
  const mouthRy = 2.5 + mouthOpen * 12.5;
  const mouthRx = 9 + mouthOpen * 6.5;

  const eyeScaleY = blinking ? 0.08 : isExcited ? 1.06 : 1;
  const browLift = isListening || emotion === "Curious" ? -4 : isEmpathetic ? 2.5 : 0;

  return (
    <div
      role={interactive ? "button" : undefined}
      tabIndex={interactive ? 0 : undefined}
      onClick={handleClick}
      onKeyDown={(e) => {
        if (interactive && (e.key === "Enter" || e.key === " ")) {
          e.preventDefault();
          handleClick();
        }
      }}
      aria-label={`${profile.name} ${profile.title} Avatar`}
      style={{
        position: "relative",
        width: size,
        height: size,
        display: "inline-flex",
        alignItems: "center",
        justifyContent: "center",
        cursor: interactive ? "pointer" : "default",
        userSelect: "none",
        WebkitTapHighlightColor: "transparent",
      }}
    >
      {/* Outer Reactive Glow Halo */}
      <div
        style={{
          position: "absolute",
          inset: -size * 0.06,
          borderRadius: "50%",
          background: `radial-gradient(circle, ${auraColor} 0%, rgba(15,23,42,0) 70%)`,
          transform: `scale(${1 + (isSpeaking ? mouthOpen * 0.14 : energyLevel * 0.16)})`,
          transition: "transform 110ms ease-out, background 260ms ease",
          pointerEvents: "none",
        }}
      />

      {/* Animated Pulse Ring when Listening / Thinking / Speaking */}
      {(isListening || isThinking || isSpeaking) && (
        <div
          style={{
            position: "absolute",
            inset: size * 0.02,
            borderRadius: "50%",
            border: `2px solid ${
              isListening ? "#22d3ee" : isSpeaking ? "#34d399" : "#c084fc"
            }`,
            opacity: 0.55,
            transform: `scale(${1.02 + (isSpeaking ? mouthOpen * 0.09 : energyLevel * 0.1)})`,
            transition: "transform 100ms ease-out",
            pointerEvents: "none",
          }}
        />
      )}

      {/* Main Avatar SVG */}
      <svg
        viewBox="0 0 240 240"
        width={size}
        height={size}
        style={{
          position: "relative",
          zIndex: 2,
          transform: `scale(${scale}) ${headTilt}`,
          transition: "transform 150ms cubic-bezier(0.22, 1, 0.36, 1)",
          filter: "drop-shadow(0 12px 24px rgba(2, 6, 23, 0.55))",
        }}
      >
        <defs>
          <radialGradient id={`${uid}-bg`} cx="40%" cy="30%" r="72%">
            <stop offset="0%" stopColor={profile.accentFrom} stopOpacity="0.34" />
            <stop offset="65%" stopColor="#0f172a" stopOpacity="0.92" />
            <stop offset="100%" stopColor="#020617" stopOpacity="0.98" />
          </radialGradient>

          <radialGradient id={`${uid}-panda-fur`} cx="45%" cy="35%" r="68%">
            <stop offset="0%" stopColor="#ffffff" />
            <stop offset="78%" stopColor="#f1f5f9" />
            <stop offset="100%" stopColor="#cbd5e1" />
          </radialGradient>

          <radialGradient id={`${uid}-skin-light`} cx="45%" cy="35%" r="65%">
            <stop offset="0%" stopColor="#ffebd8" />
            <stop offset="75%" stopColor="#fdd2b1" />
            <stop offset="100%" stopColor="#f2b287" />
          </radialGradient>

          <radialGradient id={`${uid}-skin-warm`} cx="45%" cy="35%" r="65%">
            <stop offset="0%" stopColor="#f8d5b8" />
            <stop offset="75%" stopColor="#e6b087" />
            <stop offset="100%" stopColor="#cd8d62" />
          </radialGradient>

          <linearGradient id={`${uid}-ring`} x1="0%" y1="0%" x2="100%" y2="100%">
            <stop offset="0%" stopColor={profile.accentFrom} />
            <stop offset="100%" stopColor={profile.accentTo} />
          </linearGradient>

          <clipPath id={`${uid}-circle-clip`}>
            <circle cx="120" cy="120" r="106" />
          </clipPath>
        </defs>

        {/* Circular Avatar Frame */}
        <circle
          cx="120"
          cy="120"
          r="108"
          fill={`url(#${uid}-bg)`}
          stroke={`url(#${uid}-ring)`}
          strokeWidth="4"
        />

        {/* Subtle Inner Sparkles when Speaking or Excited */}
        {(isSpeaking || isExcited) && (
          <g opacity="0.85">
            <circle cx="44" cy="58" r="3" fill="#fde047" />
            <circle cx="196" cy="64" r="3.5" fill="#67e8f9" />
            <circle cx="52" cy="172" r="2.5" fill="#f9a8d4" />
            <circle cx="192" cy="166" r="2.8" fill="#a7f3d0" />
          </g>
        )}

        <g clipPath={`url(#${uid}-circle-clip)`}>
          {/* ==================== 1. MOCHI BABY PANDA ==================== */}
          {avatarId === "panda" && (
            <g>
              {/* Soft Panda Body / Shoulders */}
              <ellipse cx="120" cy="218" rx="66" ry="44" fill="#1e293b" />
              <ellipse cx="120" cy="222" rx="42" ry="30" fill="#f8fafc" />

              {/* Cute Round Ears (wiggle on listen) */}
              <g
                style={{
                  transformOrigin: "68px 68px",
                  transform: isListening ? "rotate(-9deg)" : "rotate(0deg)",
                  transition: "transform 200ms ease",
                }}
              >
                <circle cx="64" cy="66" r="26" fill="#1e293b" />
                <circle cx="66" cy="68" r="13" fill="#334155" />
                <circle cx="67" cy="69" r="7" fill="#fda4af" opacity="0.45" />
              </g>
              <g
                style={{
                  transformOrigin: "172px 68px",
                  transform: isListening ? "rotate(9deg)" : "rotate(0deg)",
                  transition: "transform 200ms ease",
                }}
              >
                <circle cx="176" cy="66" r="26" fill="#1e293b" />
                <circle cx="174" cy="68" r="13" fill="#334155" />
                <circle cx="173" cy="69" r="7" fill="#fda4af" opacity="0.45" />
              </g>

              {/* Chubby White Panda Head */}
              <ellipse cx="120" cy="126" rx="74" ry="64" fill={`url(#${uid}-panda-fur)`} />
              {/* Cute Little Head Fur Tuft */}
              <path
                d="M112 63 Q120 48 126 62 Q132 52 133 65"
                fill="#ffffff"
                stroke="#e2e8f0"
                strokeWidth="2"
              />

              {/* Classic Dark Eye Patches */}
              <ellipse
                cx="88"
                cy="121"
                rx="22"
                ry="18"
                transform="rotate(-16 88 121)"
                fill="#1e293b"
              />
              <ellipse
                cx="152"
                cy="121"
                rx="22"
                ry="18"
                transform="rotate(16 152 121)"
                fill="#1e293b"
              />

              {/* Glossy Blinking Eyes */}
              <g
                style={{
                  transformOrigin: "89px 119px",
                  transform: `scaleY(${eyeScaleY})`,
                  transition: "transform 90ms ease",
                }}
              >
                <circle cx="89" cy="119" r="9.5" fill="#020617" />
                <circle cx="92" cy="115" r="3.6" fill="#ffffff" />
                <circle cx="85.5" cy="122.5" r="1.7" fill="#bae6fd" />
              </g>
              <g
                style={{
                  transformOrigin: "151px 119px",
                  transform: `scaleY(${eyeScaleY})`,
                  transition: "transform 90ms ease",
                }}
              >
                <circle cx="151" cy="119" r="9.5" fill="#020617" />
                <circle cx="154" cy="115" r="3.6" fill="#ffffff" />
                <circle cx="147.5" cy="122.5" r="1.7" fill="#bae6fd" />
              </g>

              {/* Rosy Blush Cheeks */}
              <ellipse
                cx="66"
                cy="142"
                rx="13"
                ry="7.5"
                fill="#fb7185"
                opacity={isExcited || isSpeaking ? 0.55 : 0.35}
              />
              <ellipse
                cx="174"
                cy="142"
                rx="13"
                ry="7.5"
                fill="#fb7185"
                opacity={isExcited || isSpeaking ? 0.55 : 0.35}
              />

              {/* Cute Button Nose */}
              <ellipse cx="120" cy="136" rx="9.5" ry="6.5" fill="#0f172a" />
              <ellipse cx="117.5" cy="134" rx="3" ry="1.6" fill="#64748b" />

              {/* Real-time Lip-Sync Mouth */}
              {mouthOpen > 0.12 ? (
                <g>
                  <ellipse
                    cx="120"
                    cy={152 + mouthOpen * 3}
                    rx={mouthRx}
                    ry={mouthRy}
                    fill="#881337"
                    stroke="#0f172a"
                    strokeWidth="2.2"
                  />
                  <ellipse
                    cx="120"
                    cy={155 + mouthOpen * 6}
                    rx={mouthRx * 0.65}
                    ry={mouthRy * 0.48}
                    fill="#fb7185"
                  />
                </g>
              ) : (
                <path
                  d="M107 148 Q113.5 156 120 148 Q126.5 156 133 148"
                  fill="none"
                  stroke="#0f172a"
                  strokeWidth="3"
                  strokeLinecap="round"
                />
              )}

              {/* Cute Little Paws (bob slightly while speaking) */}
              <g
                style={{
                  transform: isSpeaking
                    ? `translateY(${-mouthOpen * 7}px)`
                    : "translateY(0px)",
                  transition: "transform 110ms ease",
                }}
              >
                <ellipse
                  cx="76"
                  cy="202"
                  rx="20"
                  ry="15"
                  transform="rotate(20 76 202)"
                  fill="#0f172a"
                />
                <circle cx="75" cy="202" r="5" fill="#fda4af" opacity="0.55" />
                <ellipse
                  cx="164"
                  cy="202"
                  rx="20"
                  ry="15"
                  transform="rotate(-20 164 202)"
                  fill="#0f172a"
                />
                <circle cx="165" cy="202" r="5" fill="#fda4af" opacity="0.55" />
              </g>
            </g>
          )}

          {/* ==================== 2. CUTE CARTOON BABY (LEO) ==================== */}
          {avatarId === "baby" && (
            <g>
              {/* Pastel Baby Onesie */}
              <ellipse cx="120" cy="222" rx="64" ry="44" fill="#38bdf8" />
              <path d="M88 186 Q120 206 152 186 L146 218 Q120 228 94 218 Z" fill="#fef08a" />
              <circle cx="120" cy="204" r="5" fill="#f59e0b" />

              {/* Round Ears */}
              <circle cx="52" cy="128" r="14" fill={`url(#${uid}-skin-light)`} />
              <circle cx="188" cy="128" r="14" fill={`url(#${uid}-skin-light)`} />

              {/* Chubby Baby Head */}
              <ellipse cx="120" cy="124" rx="68" ry="64" fill={`url(#${uid}-skin-light)`} />

              {/* Adorable Baby Hair Curl */}
              <path
                d="M114 62 C106 38, 144 36, 134 62 C142 52, 152 60, 140 69"
                fill="none"
                stroke="#78350f"
                strokeWidth="7"
                strokeLinecap="round"
              />

              {/* Soft Eyebrows */}
              <path
                d={`M78 ${98 + browLift} Q90 ${92 + browLift} 102 ${97 + browLift}`}
                fill="none"
                stroke="#92400e"
                strokeWidth="3.5"
                strokeLinecap="round"
              />
              <path
                d={`M138 ${97 + browLift} Q150 ${92 + browLift} 162 ${98 + browLift}`}
                fill="none"
                stroke="#92400e"
                strokeWidth="3.5"
                strokeLinecap="round"
              />

              {/* Huge Sparkling Baby Eyes */}
              <g
                style={{
                  transformOrigin: "90px 120px",
                  transform: `scaleY(${eyeScaleY})`,
                  transition: "transform 90ms ease",
                }}
              >
                <circle cx="90" cy="120" r="14" fill="#ffffff" />
                <circle cx="91" cy="120" r="10" fill="#1e3a8a" />
                <circle cx="91" cy="120" r="6" fill="#020617" />
                <circle cx="95" cy="115" r="3.8" fill="#ffffff" />
                <circle cx="86" cy="124" r="1.8" fill="#ffffff" />
              </g>
              <g
                style={{
                  transformOrigin: "150px 120px",
                  transform: `scaleY(${eyeScaleY})`,
                  transition: "transform 90ms ease",
                }}
              >
                <circle cx="150" cy="120" r="14" fill="#ffffff" />
                <circle cx="149" cy="120" r="10" fill="#1e3a8a" />
                <circle cx="149" cy="120" r="6" fill="#020617" />
                <circle cx="153" cy="115" r="3.8" fill="#ffffff" />
                <circle cx="144" cy="124" r="1.8" fill="#ffffff" />
              </g>

              {/* Big Rosy Cheeks */}
              <ellipse cx="68" cy="140" rx="14" ry="8.5" fill="#fb7185" opacity="0.45" />
              <ellipse cx="172" cy="140" rx="14" ry="8.5" fill="#fb7185" opacity="0.45" />

              {/* Tiny Cute Nose */}
              <ellipse cx="120" cy="133" rx="5" ry="3.5" fill="#e59c73" />

              {/* Lip-Sync Baby Mouth with Cute Single Tooth */}
              {mouthOpen > 0.12 ? (
                <g>
                  <ellipse
                    cx="120"
                    cy={152 + mouthOpen * 3}
                    rx={mouthRx + 1}
                    ry={mouthRy}
                    fill="#9f1239"
                  />
                  <rect x="116" y={146 + mouthOpen} width="8" height="5" rx="2" fill="#ffffff" />
                  <ellipse
                    cx="120"
                    cy={156 + mouthOpen * 6}
                    rx={mouthRx * 0.65}
                    ry={mouthRy * 0.45}
                    fill="#fda4af"
                  />
                </g>
              ) : (
                <path
                  d="M104 148 Q120 163 136 148"
                  fill="none"
                  stroke="#9f1239"
                  strokeWidth="3.5"
                  strokeLinecap="round"
                />
              )}
            </g>
          )}

          {/* ==================== 3. COOL CARTOON BOY (AARAV) ==================== */}
          {avatarId === "boy" && (
            <g>
              {/* Modern Tech Hoodie */}
              <path d="M54 236 Q120 184 186 236 Z" fill="#1d4ed8" />
              <path d="M98 190 L120 216 L142 190 Z" fill="#0f172a" />
              <rect x="108" y="176" width="24" height="22" rx="8" fill={`url(#${uid}-skin-warm)`} />

              {/* Headphone Band */}
              <path
                d="M52 122 C52 46, 188 46, 188 122"
                fill="none"
                stroke="#0f172a"
                strokeWidth="12"
                strokeLinecap="round"
              />
              <path
                d="M56 120 C56 52, 184 52, 184 120"
                fill="none"
                stroke="#38bdf8"
                strokeWidth="3"
                strokeLinecap="round"
              />

              {/* Face */}
              <ellipse cx="120" cy="126" rx="58" ry="60" fill={`url(#${uid}-skin-warm)`} />

              {/* Stylish Spiky Cartoon Hair */}
              <path
                d="M62 114 C60 66, 98 52, 128 54 C156 56, 182 74, 178 114 C168 92, 152 84, 134 88 C122 78, 102 82, 86 94 C74 96, 68 104, 62 114 Z"
                fill="#0f172a"
              />
              <path
                d="M84 68 Q112 58 140 72"
                fill="none"
                stroke="#4f46e5"
                strokeWidth="4"
                strokeLinecap="round"
                opacity="0.7"
              />

              {/* Glowing Ear Cups (Pulse with audio energy) */}
              <rect x="44" y="106" width="18" height="40" rx="9" fill="#0f172a" stroke="#38bdf8" strokeWidth="2.5" />
              <rect
                x="49"
                y="116"
                width="8"
                height="20"
                rx="4"
                fill={isListening ? "#22d3ee" : isSpeaking ? "#34d399" : "#60a5fa"}
                opacity={0.6 + Math.max(mouthOpen, energyLevel) * 0.4}
              />
              <rect x="178" y="106" width="18" height="40" rx="9" fill="#0f172a" stroke="#38bdf8" strokeWidth="2.5" />
              <rect
                x="183"
                y="116"
                width="8"
                height="20"
                rx="4"
                fill={isListening ? "#22d3ee" : isSpeaking ? "#34d399" : "#60a5fa"}
                opacity={0.6 + Math.max(mouthOpen, energyLevel) * 0.4}
              />

              {/* Expressive Eyebrows */}
              <path
                d={`M82 ${106 + browLift} Q94 ${101 + browLift} 105 ${105 + browLift}`}
                fill="none"
                stroke="#0f172a"
                strokeWidth="4"
                strokeLinecap="round"
              />
              <path
                d={`M135 ${105 + browLift} Q146 ${101 + browLift} 158 ${106 + browLift}`}
                fill="none"
                stroke="#0f172a"
                strokeWidth="4"
                strokeLinecap="round"
              />

              {/* Sharp Anime/Cartoon Eyes */}
              <g
                style={{
                  transformOrigin: "94px 124px",
                  transform: `scaleY(${eyeScaleY})`,
                  transition: "transform 90ms ease",
                }}
              >
                <ellipse cx="94" cy="124" rx="11" ry="12" fill="#ffffff" />
                <circle cx="95" cy="124" r="7.5" fill="#0f172a" />
                <circle cx="98" cy="120" r="2.8" fill="#ffffff" />
              </g>
              <g
                style={{
                  transformOrigin: "146px 124px",
                  transform: `scaleY(${eyeScaleY})`,
                  transition: "transform 90ms ease",
                }}
              >
                <ellipse cx="146" cy="124" rx="11" ry="12" fill="#ffffff" />
                <circle cx="145" cy="124" r="7.5" fill="#0f172a" />
                <circle cx="148" cy="120" r="2.8" fill="#ffffff" />
              </g>

              {/* Nose */}
              <path d="M120 128 L117 139 L123 140" fill="none" stroke="#b97b52" strokeWidth="2.5" strokeLinecap="round" />

              {/* Lip-Sync Mouth */}
              {mouthOpen > 0.12 ? (
                <g>
                  <ellipse cx="120" cy={156 + mouthOpen * 2} rx={mouthRx} ry={mouthRy} fill="#7f1d1d" />
                  <path d={`M${120 - mouthRx + 2} ${154} Q120 ${158} ${120 + mouthRx - 2} ${154}`} fill="#ffffff" />
                  <ellipse cx="120" cy={160 + mouthOpen * 4} rx={mouthRx * 0.6} ry={mouthRy * 0.4} fill="#f43f5e" />
                </g>
              ) : (
                <path
                  d="M105 154 Q120 164 136 153"
                  fill="none"
                  stroke="#7c2d12"
                  strokeWidth="3.5"
                  strokeLinecap="round"
                />
              )}
            </g>
          )}

          {/* ==================== 4. SMART PRO MAN (KABIR) ==================== */}
          {avatarId === "man" && (
            <g>
              {/* Smart Blazer & Shirt */}
              <path d="M46 238 Q120 182 194 238 Z" fill="#1e293b" />
              <path d="M98 188 L120 226 L142 188 Z" fill="#f8fafc" />
              <path d="M116 202 L120 226 L124 202 Z" fill="#10b981" />
              <rect x="106" y="172" width="28" height="24" rx="8" fill={`url(#${uid}-skin-warm)`} />

              {/* Ears */}
              <ellipse cx="62" cy="128" rx="9" ry="14" fill={`url(#${uid}-skin-warm)`} />
              <ellipse cx="178" cy="128" rx="9" ry="14" fill={`url(#${uid}-skin-warm)`} />

              {/* Face */}
              <rect x="66" y="68" width="108" height="118" rx="48" fill={`url(#${uid}-skin-warm)`} />

              {/* Clean Styled Hair */}
              <path
                d="M64 114 C62 64, 94 48, 124 50 C156 52, 178 72, 176 114 C166 86, 146 76, 118 78 C92 80, 74 90, 64 114 Z"
                fill="#0f172a"
              />

              {/* Subtle Beard / Jawline Shadow */}
              <path
                d="M72 146 C78 178, 102 188, 120 188 C138 188, 162 178, 168 146 C156 164, 138 170, 120 170 C102 170, 84 164, 72 146 Z"
                fill="#1e293b"
                opacity="0.34"
              />

              {/* Eyebrows */}
              <path
                d={`M80 ${105 + browLift} Q94 ${101 + browLift} 108 ${105 + browLift}`}
                fill="none"
                stroke="#0f172a"
                strokeWidth="4"
                strokeLinecap="round"
              />
              <path
                d={`M132 ${105 + browLift} Q146 ${101 + browLift} 160 ${105 + browLift}`}
                fill="none"
                stroke="#0f172a"
                strokeWidth="4"
                strokeLinecap="round"
              />

              {/* Eyes + Sleek Modern Glasses */}
              <g
                style={{
                  transformOrigin: "94px 122px",
                  transform: `scaleY(${eyeScaleY})`,
                  transition: "transform 90ms ease",
                }}
              >
                <ellipse cx="94" cy="122" rx="9" ry="8.5" fill="#ffffff" />
                <circle cx="94" cy="122" r="5.5" fill="#0f172a" />
                <circle cx="96" cy="120" r="2" fill="#ffffff" />
              </g>
              <g
                style={{
                  transformOrigin: "146px 122px",
                  transform: `scaleY(${eyeScaleY})`,
                  transition: "transform 90ms ease",
                }}
              >
                <ellipse cx="146" cy="122" rx="9" ry="8.5" fill="#ffffff" />
                <circle cx="146" cy="122" r="5.5" fill="#0f172a" />
                <circle cx="148" cy="120" r="2" fill="#ffffff" />
              </g>
              {/* Glasses Frame */}
              <rect x="76" y="110" width="36" height="24" rx="8" fill="rgba(56,189,248,0.08)" stroke="#334155" strokeWidth="2.8" />
              <rect x="128" y="110" width="36" height="24" rx="8" fill="rgba(56,189,248,0.08)" stroke="#334155" strokeWidth="2.8" />
              <line x1="112" y1="121" x2="128" y2="121" stroke="#334155" strokeWidth="2.8" />

              {/* Nose */}
              <path d="M120 124 L117 139 L124 140" fill="none" stroke="#a76f4b" strokeWidth="2.4" strokeLinecap="round" />

              {/* Lip-Sync Mouth */}
              {mouthOpen > 0.12 ? (
                <g>
                  <ellipse cx="120" cy={156 + mouthOpen * 2} rx={mouthRx} ry={mouthRy * 0.88} fill="#7f1d1d" />
                  <ellipse cx="120" cy={159 + mouthOpen * 3} rx={mouthRx * 0.55} ry={mouthRy * 0.35} fill="#fb7185" />
                </g>
              ) : (
                <path
                  d="M106 154 Q120 163 134 154"
                  fill="none"
                  stroke="#7c2d12"
                  strokeWidth="3.2"
                  strokeLinecap="round"
                />
              )}
            </g>
          )}

          {/* ==================== 5. SWEET CARTOON GIRL (MEERA) ==================== */}
          {avatarId === "girl" && (
            <g>
              {/* Flowing Back Hair */}
              <path
                d="M52 118 C48 172, 54 218, 74 232 L166 232 C186 218, 192 172, 188 118 C184 58, 152 46, 120 46 C88 46, 56 58, 52 118 Z"
                fill="#291528"
              />

              {/* Pastel Lavender Top */}
              <path d="M62 238 Q120 186 178 238 Z" fill="#a855f7" />
              <rect x="108" y="172" width="24" height="24" rx="10" fill={`url(#${uid}-skin-light)`} />

              {/* Soft Face */}
              <ellipse cx="120" cy="124" rx="56" ry="58" fill={`url(#${uid}-skin-light)`} />

              {/* Front Swept Bangs & Cute Hairclip */}
              <path
                d="M64 114 C68 68, 100 54, 128 56 C158 58, 176 76, 176 116 C162 94, 142 84, 118 88 C98 92, 80 100, 64 114 Z"
                fill="#3b1d36"
              />
              <rect
                x="150"
                y="84"
                width="18"
                height="6"
                rx="3"
                transform="rotate(22 159 87)"
                fill="#f472b6"
              />

              {/* Soft Eyebrows */}
              <path
                d={`M82 ${104 + browLift} Q94 ${99 + browLift} 105 ${104 + browLift}`}
                fill="none"
                stroke="#4a2545"
                strokeWidth="3"
                strokeLinecap="round"
              />
              <path
                d={`M135 ${104 + browLift} Q146 ${99 + browLift} 158 ${104 + browLift}`}
                fill="none"
                stroke="#4a2545"
                strokeWidth="3"
                strokeLinecap="round"
              />

              {/* Expressive Sparkling Eyes + Lashes */}
              <g
                style={{
                  transformOrigin: "94px 122px",
                  transform: `scaleY(${eyeScaleY})`,
                  transition: "transform 90ms ease",
                }}
              >
                <ellipse cx="94" cy="122" rx="11.5" ry="12" fill="#ffffff" />
                <circle cx="95" cy="122" r="8" fill="#4c1d95" />
                <circle cx="95" cy="122" r="4.5" fill="#020617" />
                <circle cx="98.5" cy="118" r="3" fill="#ffffff" />
                <path d="M81 116 L86 119" stroke="#1e1b4b" strokeWidth="2.4" strokeLinecap="round" />
              </g>
              <g
                style={{
                  transformOrigin: "146px 122px",
                  transform: `scaleY(${eyeScaleY})`,
                  transition: "transform 90ms ease",
                }}
              >
                <ellipse cx="146" cy="122" rx="11.5" ry="12" fill="#ffffff" />
                <circle cx="145" cy="122" r="8" fill="#4c1d95" />
                <circle cx="145" cy="122" r="4.5" fill="#020617" />
                <circle cx="148.5" cy="118" r="3" fill="#ffffff" />
                <path d="M159 116 L154 119" stroke="#1e1b4b" strokeWidth="2.4" strokeLinecap="round" />
              </g>

              {/* Soft Blush */}
              <ellipse cx="76" cy="138" rx="11" ry="6" fill="#f472b6" opacity="0.4" />
              <ellipse cx="164" cy="138" rx="11" ry="6" fill="#f472b6" opacity="0.4" />

              {/* Tiny Nose */}
              <path d="M119 131 Q120 137 122 136" fill="none" stroke="#d99771" strokeWidth="2.2" strokeLinecap="round" />

              {/* Lip-Sync Mouth */}
              {mouthOpen > 0.12 ? (
                <g>
                  <ellipse cx="120" cy={152 + mouthOpen * 2} rx={mouthRx * 0.92} ry={mouthRy * 0.92} fill="#9d174d" />
                  <ellipse cx="120" cy={156 + mouthOpen * 4} rx={mouthRx * 0.55} ry={mouthRy * 0.4} fill="#f472b6" />
                </g>
              ) : (
                <path
                  d="M107 150 Q120 161 133 150"
                  fill="none"
                  stroke="#be185d"
                  strokeWidth="3.2"
                  strokeLinecap="round"
                />
              )}
            </g>
          )}
        </g>
      </svg>
    </div>
  );
}
