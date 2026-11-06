import React from "react";
import type { Metadata, Viewport } from "next";
import { ThemeProvider } from "@/context/ThemeContext";
import { AuthProvider } from "@/context/AuthContext";
import { AppShell } from "@/components/AppShell/AppShell";
import "@/styles/globals.css";
export const metadata: Metadata = {
  title: "LUMO AI",
  description: "LUMO AI — Intelligent Multi-Model Assistant",
  manifest: "/manifest.json",
  icons: { icon: "/icon-192.png", shortcut: "/icon-192.png", apple: "/icon-192.png" },
  appleWebApp: { capable: true, statusBarStyle: "black-translucent", title: "LUMO AI" },
};
export const viewport: Viewport = { themeColor: "#F97316", width: "device-width", initialScale: 1 };
const B = `window.__lumoDeferredPrompt=null;window.addEventListener("beforeinstallprompt",function(e){e.preventDefault();window.__lumoDeferredPrompt=e;window.dispatchEvent(new Event("lumo-pwa-ready"));});if("serviceWorker" in navigator){navigator.serviceWorker.register("/sw.js",{scope:"/"}).catch(function(){});}try{var l=document.querySelector('link[rel="manifest"]');if(l)l.setAttribute("crossorigin","use-credentials");}catch(e){}`;
export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en" data-theme="dark" suppressHydrationWarning>
      <body>
        <script dangerouslySetInnerHTML={{ __html: B }} />
        <ThemeProvider><AuthProvider><AppShell>{children}</AppShell></AuthProvider></ThemeProvider>
      </body>
    </html>
  );
}
