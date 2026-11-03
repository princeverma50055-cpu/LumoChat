"use client";

import React, { Suspense, useState } from "react";
import { useSearchParams } from "next/navigation";
import { Button, Card } from "@lumo/ui";
import { useAuth } from "@/context/AuthContext";
import styles from "../login/auth.module.css";

function ResetPasswordContent() {
  const searchParams = useSearchParams();
  const { apiClient } = useAuth();

  const [email, setEmail] = useState("");
  const [token, setToken] = useState(searchParams.get("token") || "");
  const [newPassword, setNewPassword] = useState("");
  const [message, setMessage] = useState<string | null>(null);
  const [devResetToken, setDevResetToken] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [isLoading, setIsLoading] = useState(false);

  const handleRequestReset = async (e: React.FormEvent) => {
    e.preventDefault();
    setErrorMsg(null);
    setMessage(null);
    setIsLoading(true);
    try {
      const res = await apiClient.requestPasswordReset(email);
      setMessage(
        `Reset request processed. Email delivery status: ${res.email_delivery_status}.`
      );
      if (res.reset_token_dev_only) {
        setDevResetToken(res.reset_token_dev_only);
        setToken(res.reset_token_dev_only);
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Reset request failed.");
    } finally {
      setIsLoading(false);
    }
  };

  const handleConfirmReset = async (e: React.FormEvent) => {
    e.preventDefault();
    setErrorMsg(null);
    setMessage(null);
    setIsLoading(true);
    try {
      await apiClient.confirmPasswordReset(token, newPassword);
      setMessage(
        "Password updated and all prior sessions revoked. You may now sign in."
      );
    } catch (err) {
      setErrorMsg(
        err instanceof Error ? err.message : "Password reset confirmation failed."
      );
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div className={styles.authWrapper}>
      <Card padding="lg">
        <h1 className={styles.formHeading}>Reset LUMO Password</h1>
        <p className={styles.formSubheading}>
          Resetting your password immediately revokes all existing active sessions.
        </p>

        {errorMsg && (
          <div role="alert" className={styles.errorBox}>
            {errorMsg}
          </div>
        )}
        {message && (
          <div role="status" className={styles.successBox}>
            {message}
          </div>
        )}
        {devResetToken && (
          <div className={styles.devTokenBox}>
            <strong>Development Reset Token Auto-Filled:</strong>{" "}
            <code>{devResetToken}</code>
          </div>
        )}

        <form onSubmit={handleRequestReset} className={styles.form}>
          <div className={styles.fieldGroup}>
            <label htmlFor="reset-email" className={styles.label}>
              Step 1: Request Reset Token by Email
            </label>
            <input
              id="reset-email"
              type="email"
              required
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              className={styles.input}
              placeholder="you@projectxhub.in"
            />
          </div>
          <Button
            type="submit"
            variant="secondary"
            fullWidth
            isLoading={isLoading}
          >
            Request Password Reset Token
          </Button>
        </form>

        <hr
          style={{
            margin: "1.5rem 0",
            border: "none",
            borderTop: "1px solid var(--lumo-border-subtle)",
          }}
        />

        <form onSubmit={handleConfirmReset} className={styles.form}>
          <div className={styles.fieldGroup}>
            <label htmlFor="reset-token" className={styles.label}>
              Step 2: Reset Token
            </label>
            <input
              id="reset-token"
              type="text"
              required
              value={token}
              onChange={(e) => setToken(e.target.value)}
              className={styles.input}
            />
          </div>

          <div className={styles.fieldGroup}>
            <label htmlFor="reset-new-password" className={styles.label}>
              New Strong Password
            </label>
            <input
              id="reset-new-password"
              type="password"
              required
              minLength={10}
              value={newPassword}
              onChange={(e) => setNewPassword(e.target.value)}
              className={styles.input}
            />
          </div>

          <Button
            type="submit"
            variant="primary"
            fullWidth
            isLoading={isLoading}
          >
            Confirm New Password
          </Button>
        </form>
      </Card>
    </div>
  );
}

export default function ResetPasswordPage() {
  return (
    <Suspense fallback={<div aria-busy="true">Loading password reset...</div>}>
      <ResetPasswordContent />
    </Suspense>
  );
}
