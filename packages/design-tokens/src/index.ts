/**
 * LUMO Platform — Programmatic Design Token Exports
 * Parent Organization: ProjectX Hub (https://projectxhub.in)
 * Founder & Owner: Prince Verma
 */

export const LUMO_TOKENS = {
  colors: {
    dark: {
      canvas: "#060913",
      surface1: "#0c1222",
      surface2: "#121b31",
      surface3: "#1a2642",
      textPrimary: "#f2f6ff",
      textSecondary: "#b0c0de",
      textMuted: "#7689ad",
    },
    light: {
      canvas: "#f8faff",
      surface1: "#ffffff",
      surface2: "#f1f5fe",
      surface3: "#e4ecfb",
      textPrimary: "#0b132b",
      textSecondary: "#334155",
      textMuted: "#64748b",
    },
    accents: {
      blue: "#3b82f6",
      violet: "#8b5cf6",
      cyan: "#06b6d4",
    },
  },
  radii: {
    xs: "6px",
    sm: "8px",
    md: "12px",
    lg: "16px",
    xl: "24px",
    pill: "9999px",
  },
  breakpoints: {
    sm: 640,
    md: 768,
    lg: 1024,
    xl: 1280,
  },
} as const;
