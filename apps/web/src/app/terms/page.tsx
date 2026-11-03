import React from "react";
import { LUMO_BRAND } from "@lumo/types";
import { Card } from "@lumo/ui";

export default function TermsOfServicePage() {
  return (
    <Card padding="lg" style={{ maxWidth: "860px", margin: "0 auto" }}>
      <h1 style={{ marginTop: 0 }}>LUMO Terms of Service</h1>
      <p style={{ color: "var(--lumo-text-muted)", fontSize: "0.875rem" }}>
        Effective Date: November 1, 2026 | Parent Organization: {LUMO_BRAND.parentOrganization} ({LUMO_BRAND.officialWebsite})
      </p>

      <h2>1. Ownership &amp; Intellectual Property</h2>
      <p>
        {LUMO_BRAND.ownershipStatement} Founder &amp; Owner: {LUMO_BRAND.founderAndOwner}.
      </p>

      <h2>2. Honest Service Availability</h2>
      <p>
        LUMO provides access to self-hosted AI models according to your active
        subscription plan entitlements (FREE, PLUS, PRO, ULTRA). If a model checkpoint or
        hardware worker is undergoing maintenance or unconfigured, LUMO explicitly reports
        the service status without simulating responses.
      </p>

      <h2>3. Sandboxed Code &amp; API Usage</h2>
      <p>
        Automated developer API usage requires a valid <code>lumo_live_</code> or{" "}
        <code>lumo_test_</code> key and must comply with per-key rate limits. Attempting
        to bypass container sandboxes or rate limits results in immediate key revocation.
      </p>
    </Card>
  );
}
