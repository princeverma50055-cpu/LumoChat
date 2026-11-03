import React from "react";
import Link from "next/link";
import { LUMO_BRAND } from "@lumo/types";
import styles from "./BrandLogo.module.css";

export interface BrandLogoProps {
  showTagline?: boolean;
  size?: "sm" | "md" | "lg";
  href?: string;
}

export const BrandLogo: React.FC<BrandLogoProps> = ({
  showTagline = false,
  size = "md",
  href = "/",
}) => {
  return (
    <Link
      href={href}
      className={`${styles.brandLink} ${styles[`size-${size}`]}`}
      aria-label={`${LUMO_BRAND.productName} — ${LUMO_BRAND.parentOrganization}`}
    >
      <span className={styles.emblemWrapper} aria-hidden="true">
        <svg
          viewBox="0 0 40 40"
          fill="none"
          xmlns="http://www.w3.org/2000/svg"
          className={styles.svgIcon}
        >
          <defs>
            <linearGradient id="lumoPrismGrad" x1="4" y1="4" x2="36" y2="36" gradientUnits="userSpaceOnUse">
              <stop offset="0%" stopColor="#3B82F6" />
              <stop offset="52%" stopColor="#8B5CF6" />
              <stop offset="100%" stopColor="#06B6D4" />
            </linearGradient>
          </defs>
          <rect
            x="3"
            y="3"
            width="34"
            height="34"
            rx="10"
            stroke="url(#lumoPrismGrad)"
            strokeWidth="2.5"
            fill="rgba(12, 18, 34, 0.75)"
          />
          <path
            d="M14 11V26H27"
            stroke="url(#lumoPrismGrad)"
            strokeWidth="3.2"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
          <circle cx="26.5" cy="14.5" r="3.2" fill="#06B6D4" />
        </svg>
      </span>
      <span className={styles.textColumn}>
        <span className={styles.wordmarkRow}>
          <span className={styles.productName}>{LUMO_BRAND.productName}</span>
          <span className={styles.orgBadge}>{LUMO_BRAND.parentOrganization}</span>
        </span>
        {showTagline && (
          <span className={styles.tagline}>{LUMO_BRAND.tagline}</span>
        )}
      </span>
    </Link>
  );
};
