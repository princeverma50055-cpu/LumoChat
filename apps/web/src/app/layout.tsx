import React from "react";
import type { Metadata, Viewport } from "next";
import { Inter, JetBrains_Mono } from "next/font/google";
import { ThemeProvider } from "@/context/ThemeContext";
import { AuthProvider } from "@/context/AuthContext";
import { AppShell } from "@/components/AppShell/AppShell";
import "@/styles/globals.css";

const inter = Inter({
  subsets: ["latin"],
  display: "swap",
  variable: "--font-inter",
});

const jetbrainsMono = JetBrains_Mono({
  subsets: ["latin"],
  display: "swap",
  variable: "--font-jetbrains-mono",
});

export const metadata: Metadata = {
  title: {
    default: "LUMO AI — Intelligence Without Limits",
    template: "%s | LUMO AI",
  },
  description:
    "LUMO AI by ProjectX Hub — Independent, self-hosted multi-model AI platform.",
  manifest: "/manifest.json",
  icons: {
    icon: "/icon-192.png",
    shortcut: "/icon-192.png",
    apple: "/icon-192.png",
  },
  appleWebApp: {
    capable: true,
    statusBarStyle: "default",
    title: "LUMO AI",
  },
};

export const viewport: Viewport = {
  width: "device-width",
  initialScale: 1,
  themeColor: [
    { media: "(prefers-color-scheme: light)", color: "#2563EB" },
    { media: "(prefers-color-scheme: dark)", color: "#0B1120" },
  ],
};

/**
 * Inline pre-hydration bootstrap:
 * 1. Prevents any light/dark theme flash (FOUC) on initial page load.
 * 2. Preserves PWA install prompt capture, Service Worker registration, and manifest credentials.
 */
const LUMO_BOOTSTRAP_SCRIPT = `
(function() {
  try {
    var saved = localStorage.getItem("lumo_theme_preference") || localStorage.getItem("lumo_theme_pref") || "system";
    var prefersDark = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
    var resolved = saved === "dark" || saved === "light" ? saved : (prefersDark ? "dark" : "light");
    var root = document.documentElement;
    root.setAttribute("data-theme", resolved);
    root.setAttribute("data-lumo-theme", resolved);
    root.style.colorScheme = resolved;
    root.classList.remove("light", "dark");
    root.classList.add(resolved);
  } catch (e) {}

  window.__lumoDeferredPrompt = null;
  window.addEventListener("beforeinstallprompt", function(e) {
    e.preventDefault();
    window.__lumoDeferredPrompt = e;
    window.dispatchEvent(new Event("lumo-pwa-ready"));
  });

  if ("serviceWorker" in navigator) {
    navigator.serviceWorker.register("/sw.js", { scope: "/" }).catch(function() {});
  }

  try {
    var manifestLink = document.querySelector('link[rel="manifest"]');
    if (manifestLink) {
      manifestLink.setAttribute("crossorigin", "use-credentials");
    }
  } catch (e) {}
})();
`;

export default function RootLayout({
  children,
}: Readonly<{ children: React.ReactNode }>) {
  return (
    <html
      lang="en"
      className={`${inter.variable} ${jetbrainsMono.variable}`}
      suppressHydrationWarning
    >
      <head>
        <script dangerouslySetInnerHTML={{ __html: LUMO_BOOTSTRAP_SCRIPT }} />
      </head>
      <body className="lumo-body antialiased">
        <ThemeProvider>
          <AuthProvider>
            <AppShell>{children}</AppShell>
          </AuthProvider>
        </ThemeProvider>
      </body>
    </html>
  );
}
