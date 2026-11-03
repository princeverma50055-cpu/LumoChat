"use client";

import React, { Suspense, useState } from "react";
import { useSearchParams } from "next/navigation";
import { Button, Card } from "@lumo/ui";
import { useAuth } from "@/context/AuthContext";
import styles from "../login/auth.module.css";

function VerifyEmailContent() {
  const searchParams = useSearchParams();
  const { apiClient, refreshUser } = useAuth();

  const [token, setToken] = useState(searchParams.get("token") || "");
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [isLoading, setIsLoading] = useState(false);

  const handleVerify = async (e: React.FormEvent) => {
    e.preventDefault();
    setErrorMsg(null);
    setStatusMsg(null);
    setIsLoading(true);
    try {
      const updated = await apiClient.verifyEmail(token.trim());
      await refreshUser();
      setStatusMsg(
        `Email verified for ${updated.email}. Account status: ${updated.status}.`
      );
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Verification failed.");
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div className={styles.authWrapper}>
      <Card padding="lg">
        <h1 className={styles.formHeading}>Verify Your Email</h1>
        <p className={styles.formSubheading}>
          Confirm your email verification token to activate full LUMO account status.
        </p>

        {errorMsg && (
          <div role="alert" className={styles.errorBox}>
            {errorMsg}
          </div>
        )}
        {statusMsg && (
          <div role="status" className={styles.successBox}>
            {statusMsg}
          </div>
        )}

        <form onSubmit={handleVerify} className={styles.form}>
          <div className={styles.fieldGroup}>
            <label htmlFor="verify-token-input" className={styles.label}>
              Verification Token
            </label>
            <input
              id="verify-token-input"
              type="text"
              required
              value={token}
              onChange={(e) => setToken(e.target.value)}
              className={styles.input}
              placeholder="Paste verification token..."
            />
          </div>
          <Button
            type="submit"
            variant="primary"
            fullWidth
            isLoading={isLoading}
            loadingText="Verifying..."
          >
            Confirm Verification
          </Button>
        </form>
      </Card>
    </div>
  );
}

export default function VerifyEmailPage() {
  return (
    <Suspense fallback={<div aria-busy="true">Loading verification...</div>}>
      <VerifyEmailContent />
    </Suspense>
  );
}
