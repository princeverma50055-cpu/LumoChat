import React from "react";
import type { Metadata } from "next";
import { LUMO_BRAND } from "@lumo/types";
import { ThemeProvider } from "@/context/ThemeContext";
import { AuthProvider } from "@/context/AuthContext";
import { AppShell } from "@/components/AppShell/AppShell";
import "@/styles/globals.css";

export const metadata: Metadata = {
  title: `${LUMO_BRAND.productName} — ${LUMO_BRAND.tagline} | ${LUMO_BRAND.parentOrganization}`,
  description: LUMO_BRAND.ownershipStatement,
  authors: [
    { name: LUMO_BRAND.founderAndOwner, url: LUMO_BRAND.officialWebsite },
  ],
  creator: LUMO_BRAND.founderAndOwner,
  publisher: LUMO_BRAND.parentOrganization,
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" data-theme="dark" suppressHydrationWarning>
      <body>
        <ThemeProvider>
          <AuthProvider>
            <AppShell>{children}</AppShell>
          </AuthProvider>
        </ThemeProvider>
      </body>
    </html>
  );
}
