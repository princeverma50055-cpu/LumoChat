import React from "react";
import Link from "next/link";
import { Button, Card } from "@lumo/ui";

export default function NotFoundPage() {
  return (
    <Card
      padding="lg"
      style={{ maxWidth: "580px", margin: "4rem auto", textAlign: "center" }}
    >
      <h1 style={{ marginTop: 0, fontSize: "2rem" }}>404 — Route Not Found</h1>
      <p style={{ color: "var(--lumo-text-secondary)", marginBottom: "1.5rem" }}>
        The requested LUMO resource or workspace module path does not exist.
      </p>
      <div style={{ display: "flex", justifyContent: "center", gap: "1rem" }}>
        <Link href="/">
          <Button variant="primary">Return to LUMO Home</Button>
        </Link>
        <Link href="/workspace">
          <Button variant="outline">Open Workspace</Button>
        </Link>
      </div>
    </Card>
  );
}
