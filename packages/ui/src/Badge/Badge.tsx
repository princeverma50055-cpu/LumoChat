import React from "react";
import styles from "./Badge.module.css";

export type BadgeTone = "brand" | "neutral" | "success" | "warning" | "error" | "cyan";

export interface BadgeProps {
  tone?: BadgeTone;
  children: React.ReactNode;
  className?: string;
}

export const Badge: React.FC<BadgeProps> = ({
  tone = "neutral",
  children,
  className = "",
}) => {
  return (
    <span className={`${styles.badge} ${styles[`tone-${tone}`]} ${className}`.trim()}>
      {children}
    </span>
  );
};
