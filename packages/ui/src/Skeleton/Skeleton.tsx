import React from "react";
import styles from "./Skeleton.module.css";

export interface SkeletonProps {
  width?: string;
  height?: string;
  borderRadius?: string;
  label?: string;
}

export const Skeleton: React.FC<SkeletonProps> = ({
  width = "100%",
  height = "1.25rem",
  borderRadius = "8px",
  label = "Loading content...",
}) => {
  return (
    <div
      role="status"
      aria-label={label}
      className={styles.skeleton}
      style={{ width, height, borderRadius }}
    />
  );
};
