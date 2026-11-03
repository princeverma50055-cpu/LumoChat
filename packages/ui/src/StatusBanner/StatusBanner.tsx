import React from "react";
import type { HonestSystemStatusCode } from "@lumo/types";
import styles from "./StatusBanner.module.css";

export interface StatusBannerProps {
  status: HonestSystemStatusCode;
  subsystemName: string;
  explanation: string;
  remediationHint?: string;
  onRetryCheck?: () => void;
  isRetrying?: boolean;
}

function getToneClass(status: HonestSystemStatusCode): string {
  switch (status) {
    case "OPERATIONAL":
      return styles.toneSuccess ?? "";
    case "DEGRADED":
    case "MODEL NOT CONFIGURED":
    case "PAYMENT PROVIDER NOT CONFIGURED":
    case "FEATURE NOT YET IMPLEMENTED":
      return styles.toneWarning ?? "";
    case "AI SERVICE UNAVAILABLE":
    case "STORAGE SERVICE UNAVAILABLE":
      return styles.toneError ?? "";
  }
}

export const StatusBanner: React.FC<StatusBannerProps> = ({
  status,
  subsystemName,
  explanation,
  remediationHint,
  onRetryCheck,
  isRetrying = false,
}) => {
  const toneClass = getToneClass(status);

  return (
    <section
      role="status"
      aria-live="polite"
      data-testid="lumo-honest-status-banner"
      data-status-code={status}
      className={`${styles.banner} ${toneClass}`}
    >
      <div className={styles.headerRow}>
        <div className={styles.badgeGroup}>
          <span className={styles.indicatorDot} aria-hidden="true" />
          <span className={styles.subsystemLabel}>{subsystemName}</span>
          <code className={styles.statusCode}>{status}</code>
        </div>
        {onRetryCheck && (
          <button
            type="button"
            onClick={onRetryCheck}
            disabled={isRetrying}
            className={styles.retryButton}
          >
            {isRetrying ? "Checking health..." : "Re-check Status"}
          </button>
        )}
      </div>
      <p className={styles.explanation}>{explanation}</p>
      {remediationHint && (
        <p className={styles.remediation}>
          <strong>Technical Action:</strong> {remediationHint}
        </p>
      )}
    </section>
  );
};
