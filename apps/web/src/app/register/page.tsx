"use client";

import React, { useState } from "react";
import Link from "next/link";
import { LUMO_BRAND } from "@lumo/types";
import { Button, Card } from "@lumo/ui";
import { useAuth } from "@/context/AuthContext";
import styles from "../login/auth.module.css";

export default function RegisterPage() {
  const { register } = useAuth();

  const [displayName, setDisplayName] = useState("");
  const [organization, setOrganization] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [devVerifyToken, setDevVerifyToken] = useState<string | null>(null);
  const [smtpStatus, setSmtpStatus] = useState<string | null>(null);
  const [isSubmitting, setIsSubmitting] = useState(false);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setErrorMsg(null);
    setDevVerifyToken(null);
    setIsSubmitting(true);

    try {
      const res = await register({
        email,
        password,
        display_name: displayName,
        organization: organization || undefined,
      });
      setSmtpStatus(res.email_delivery_status);
      if (res.verification_token_dev_only) {
        setDevVerifyToken(res.verification_token_dev_only);
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Registration failed.");
    } finally {
      setIsSubmitting(false);
    }
  };

  return (
    <div className={styles.authWrapper}>
      <Card padding="lg">
        <h1 className={styles.formHeading}>
          Create Your {LUMO_BRAND.productName} Account
        </h1>
        <p className={styles.formSubheading}>
          Independent AI Workspace owned by {LUMO_BRAND.parentOrganization}.
        </p>

        {errorMsg && (
          <div role="alert" className={styles.errorBox}>
            {errorMsg}
          </div>
        )}

        {smtpStatus && (
          <div role="status" className={styles.successBox}>
            Account created and signed in. Email delivery status:{" "}
            <code>{smtpStatus}</code>.
          </div>
        )}

        {devVerifyToken && (
          <div className={styles.devTokenBox}>
            <strong>Development Mode Verification Link:</strong> SMTP is not
            configured. Click to verify your email:{" "}
            <Link
              href={`/verify-email?token=${encodeURIComponent(devVerifyToken)}`}
              className={styles.linkAccent}
            >
              Verify Email Now &rarr;
            </Link>
          </div>
        )}

        <form onSubmit={handleSubmit} className={styles.form}>
          <div className={styles.fieldGroup}>
            <label htmlFor="reg-name" className={styles.label}>
              Full Name / Display Name
            </label>
            <input
              id="reg-name"
              type="text"
              required
              minLength={2}
              value={displayName}
              onChange={(e) => setDisplayName(e.target.value)}
              className={styles.input}
              placeholder="Prince Verma"
            />
          </div>

          <div className={styles.fieldGroup}>
            <label htmlFor="reg-org" className={styles.label}>
              Organization (Optional)
            </label>
            <input
              id="reg-org"
              type="text"
              value={organization}
              onChange={(e) => setOrganization(e.target.value)}
              className={styles.input}
              placeholder="ProjectX Hub"
            />
          </div>

          <div className={styles.fieldGroup}>
            <label htmlFor="reg-email" className={styles.label}>
              Email Address
            </label>
            <input
              id="reg-email"
              type="email"
              required
              autoComplete="email"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              className={styles.input}
              placeholder="you@projectxhub.in"
            />
          </div>

          <div className={styles.fieldGroup}>
            <label htmlFor="reg-password" className={styles.label}>
              Password (10+ chars, upper, lower, digit, symbol)
            </label>
            <input
              id="reg-password"
              type="password"
              required
              minLength={10}
              autoComplete="new-password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              className={styles.input}
            />
          </div>

          <Button
            type="submit"
            variant="primary"
            fullWidth
            isLoading={isSubmitting}
            loadingText="Creating account..."
          >
            Create Account
          </Button>
        </form>

        <div className={styles.footerLinks}>
          <span>
            Already registered?{" "}
            <Link href="/login" className={styles.linkAccent}>
              Sign In
            </Link>
          </span>
        </div>
      </Card>
    </div>
  );
}
