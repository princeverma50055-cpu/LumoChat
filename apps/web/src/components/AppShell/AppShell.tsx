"use client";

import React, { useState } from "react";
import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { LUMO_BRAND } from "@lumo/types";
import { Badge, Button } from "@lumo/ui";
import { BrandLogo } from "@/components/BrandLogo/BrandLogo";
import { ThemeToggle } from "@/components/ThemeToggle/ThemeToggle";
import { useSystemHealth } from "@/hooks/useSystemHealth";
import { useAuth } from "@/context/AuthContext";
import styles from "./AppShell.module.css";

interface NavItem {
  label: string;
  href: string;
}

const PRIMARY_NAV: readonly NavItem[] = [
  { label: "Overview", href: "/" },
  { label: "Workspace", href: "/workspace" },
  { label: "LUMO Chat", href: "/workspace?module=chat" },
  { label: "LUMO Search", href: "/workspace?module=search" },
  { label: "LUMO Code", href: "/workspace?module=code" },
  { label: "Developer API", href: "/workspace?module=api" },
] as const;

export const AppShell: React.FC<{ children: React.ReactNode }> = ({
  children,
}) => {
  const pathname = usePathname();
  const router = useRouter();
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const { health } = useSystemHealth();
  const { user, logout } = useAuth();

  const handleLogout = async () => {
    await logout();
    router.push("/login");
  };

  return (
    <div className={styles.shellWrapper}>
      <a href="#lumo-main-content" className="lumo-skip-link">
        Skip to main content
      </a>

      <header className={styles.header}>
        <div className={styles.headerInner}>
          <BrandLogo showTagline size="md" />

          <nav className={styles.desktopNav} aria-label="Primary Navigation">
            {PRIMARY_NAV.map((item) => {
              const isActive =
                item.href === "/"
                  ? pathname === "/"
                  : pathname.startsWith(item.href.split("?")[0] ?? "");
              return (
                <Link
                  key={item.href}
                  href={item.href}
                  className={`${styles.navLink} ${
                    isActive ? styles.navLinkActive : ""
                  }`}
                >
                  {item.label}
                </Link>
              );
            })}
          </nav>

          <div className={styles.actionsCluster}>
            <Badge
              tone={
                health.overallStatus === "OPERATIONAL" ? "success" : "warning"
              }
            >
              {health.overallStatus}
            </Badge>
            <ThemeToggle />

            {user ? (
              <>
                <Link href="/profile" className={styles.navLink}>
                  {user.profile.display_name}
                </Link>
                <Link href="/settings" className={styles.navLink}>
                  Settings
                </Link>
                <Button variant="outline" size="sm" onClick={handleLogout}>
                  Logout
                </Button>
              </>
            ) : (
              <>
                <Link href="/login">
                  <Button variant="ghost" size="sm">
                    Sign In
                  </Button>
                </Link>
                <Link href="/register">
                  <Button variant="primary" size="sm">
                    Create Account
                  </Button>
                </Link>
              </>
            )}

            <button
              type="button"
              className={styles.mobileMenuBtn}
              aria-expanded={mobileMenuOpen}
              aria-controls="lumo-mobile-drawer"
              aria-label="Toggle navigation menu"
              onClick={() => setMobileMenuOpen((prev) => !prev)}
            >
              <span className={styles.hamburgerBar} />
              <span className={styles.hamburgerBar} />
              <span className={styles.hamburgerBar} />
            </button>
          </div>
        </div>

        {mobileMenuOpen && (
          <nav
            id="lumo-mobile-drawer"
            className={styles.mobileDrawer}
            aria-label="Mobile Navigation"
          >
            {PRIMARY_NAV.map((item) => (
              <Link
                key={item.href}
                href={item.href}
                className={styles.mobileNavLink}
                onClick={() => setMobileMenuOpen(false)}
              >
                {item.label}
              </Link>
            ))}
            {user ? (
              <>
                <Link
                  href="/profile"
                  className={styles.mobileNavLink}
                  onClick={() => setMobileMenuOpen(false)}
                >
                  Profile ({user.profile.display_name})
                </Link>
                <Link
                  href="/settings"
                  className={styles.mobileNavLink}
                  onClick={() => setMobileMenuOpen(false)}
                >
                  Settings
                </Link>
              </>
            ) : (
              <>
                <Link
                  href="/login"
                  className={styles.mobileNavLink}
                  onClick={() => setMobileMenuOpen(false)}
                >
                  Sign In
                </Link>
                <Link
                  href="/register"
                  className={styles.mobileNavLink}
                  onClick={() => setMobileMenuOpen(false)}
                >
                  Create Account
                </Link>
              </>
            )}
          </nav>
        )}
      </header>

      <main id="lumo-main-content" className={styles.mainContent}>
        {children}
      </main>

      <footer className={styles.footer}>
        <div className={styles.footerInner}>
          <div className={styles.footerBrandCol}>
            <BrandLogo size="sm" />
            <p className={styles.ownershipText}>
              {LUMO_BRAND.ownershipStatement}
            </p>
            <p className={styles.founderText}>
              <strong>Founder &amp; Owner:</strong>{" "}
              {LUMO_BRAND.founderAndOwner} ({LUMO_BRAND.officialDesignation})
            </p>
          </div>

          <div className={styles.footerLinksGroup}>
            <div className={styles.footerCol}>
              <h3 className={styles.footerHeading}>Platform</h3>
              <Link
                href="/workspace?module=chat"
                className={styles.footerLink}
              >
                LUMO CHAT
              </Link>
              <Link
                href="/workspace?module=search"
                className={styles.footerLink}
              >
                LUMO SEARCH
              </Link>
              <Link
                href="/workspace?module=code"
                className={styles.footerLink}
              >
                LUMO CODE
              </Link>
              <Link
                href="/workspace?module=library"
                className={styles.footerLink}
              >
                LUMO LIBRARY
              </Link>
            </div>

            <div className={styles.footerCol}>
              <h3 className={styles.footerHeading}>Governance &amp; Legal</h3>
              <Link href="/privacy" className={styles.footerLink}>
                Privacy Policy
              </Link>
              <Link href="/terms" className={styles.footerLink}>
                Terms of Service
              </Link>
              <a
                href={LUMO_BRAND.officialWebsite}
                target="_blank"
                rel="noopener noreferrer"
                className={styles.footerLink}
              >
                ProjectX Hub (projectxhub.in)
              </a>
            </div>
          </div>
        </div>
        <div className={styles.copyrightBar}>
          <span>
            &copy; {new Date().getFullYear()} {LUMO_BRAND.parentOrganization}.
            Founded by {LUMO_BRAND.founderAndOwner}. All rights reserved.
          </span>
          <span className={styles.zeroExternalBadge}>
            100% Self-Hosted Runtime Architecture — Zero External AI API
            Dependencies
          </span>
        </div>
      </footer>
    </div>
  );
};
