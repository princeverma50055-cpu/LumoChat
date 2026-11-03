"use client";

import React, { useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { LUMO_BRAND } from "@lumo/types";
import { Button, Card } from "@lumo/ui";
import { useAuth } from "@/context/AuthContext";
import styles from "./auth.module.css";

export default function LoginPage() {
  const router = useRouter();
  const { login } = useAuth();

  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [isSubmitting, setIsSubmitting] = useState(false);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setErrorMsg(null);
    setIsSubmitting(true);

    try {
      await login({ email, password, device_label: "LUMO Web Client" });
      router.push("/workspace");
    } catch (err) {
      setErrorMsg(
        err instanceof Error ? err.message : "Authentication failed."
      );
    } finally {
      setIsSubmitting(false);
    }
  };

  return (
    <div className={styles.authWrapper}>
      <Card padding="lg">
        <h1 className={styles.formHeading}>Sign In to {LUMO_BRAND.productName}</h1>
        <p className={styles.formSubheading}>
          Secured with Argon2id hashing and HTTP-only session cookies ({LUMO_BRAND.parentOrganization}).
        </p>

        {errorMsg && (
          <div role="alert" className={styles.errorBox}>
            {errorMsg}
          </div>
        )}

        <form onSubmit={handleSubmit} className={styles.form}>
          <div className={styles.fieldGroup}>
            <label htmlFor="login-email" className={styles.label}>
              Email Address
            </label>
            <input
              id="login-email"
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
            <label htmlFor="login-password" className={styles.label}>
              Password
            </label>
            <input
              id="login-password"
              type="password"
              required
              autoComplete="current-password"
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
            loadingText="Authenticating..."
          >
            Sign In
          </Button>
        </form>

        <div className={styles.footerLinks}>
          <Link href="/reset-password" className={styles.linkAccent}>
            Forgot password?
          </Link>
          <span>
            New to LUMO?{" "}
            <Link href="/register" className={styles.linkAccent}>
              Create an account
            </Link>
          </span>
        </div>
      </Card>
    </div>
  );
}
