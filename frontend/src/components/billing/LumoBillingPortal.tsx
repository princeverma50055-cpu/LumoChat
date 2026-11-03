"use client";

import React, { useState, useEffect, useCallback } from "react";
import { lumoFetch } from "@lumo/api-client";

interface PlanItem {
  id: string;
  slug: "free" | "pro" | "enterprise";
  name: string;
  price_inr_paise: number;
  monthly_token_quota: number;
}

interface QuotaStatus {
  plan_slug: string;
  plan_name: string;
  monthly_token_quota: number;
  tokens_used_this_period: number;
  tokens_remaining: number;
  utilization_pct: number;
  current_period_end: string;
  quota_exceeded: boolean;
}

interface InvoiceItem {
  id: string;
  razorpay_payment_id: string | null;
  amount_inr_paise: number;
  status: string;
  issued_at: string;
}

export const LumoBillingPortal: React.FC = () => {
  const [plans, setPlans] = useState<PlanItem[]>([]);
  const [quota, setQuota] = useState<QuotaStatus | null>(null);
  const [invoices, setInvoices] = useState<InvoiceItem[]>([]);
  const [checkoutBanner, setCheckoutBanner] = useState<string | null>(null);
  const [processingPlan, setProcessingPlan] = useState<string | null>(null);

  const [pendingOrder, setPendingOrder] = useState<{
    plan_slug: "pro" | "enterprise";
    razorpay_order_id: string;
  } | null>(null);
  const [verifyPaymentId, setVerifyPaymentId] = useState("");
  const [verifySignature, setVerifySignature] = useState("");

  const loadBillingData = useCallback(async () => {
    const [plansRes, quotaRes, invRes] = await Promise.all([
      lumoFetch("/api/v1/billing/plans"),
      lumoFetch("/api/v1/billing/quota"),
      lumoFetch("/api/v1/billing/invoices"),
    ]);

    if (plansRes.ok) setPlans(await plansRes.json());
    if (quotaRes.ok) setQuota(await quotaRes.json());
    if (invRes.ok) setInvoices(await invRes.json());
  }, []);

  useEffect(() => {
    void loadBillingData();
  }, [loadBillingData]);

  const handleStartCheckout = async (planSlug: "pro" | "enterprise") => {
    setProcessingPlan(planSlug);
    setCheckoutBanner(null);

    try {
      const res = await lumoFetch("/api/v1/billing/checkout", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ plan_slug: planSlug }),
      });

      if (res.ok) {
        const order = await res.json();
        setPendingOrder({
          plan_slug: planSlug,
          razorpay_order_id: order.razorpay_order_id,
        });
        setCheckoutBanner(
          `Razorpay Order Created: ${order.razorpay_order_id} for ${order.plan_name} (₹${(
            order.amount_inr_paise / 100
          ).toLocaleString("en-IN")}). Complete HMAC verification below to activate subscription.`
        );
      }
    } finally {
      setProcessingPlan(null);
    }
  };

  const handleVerifyPayment = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!pendingOrder || !verifyPaymentId.trim() || !verifySignature.trim()) return;

    const res = await lumoFetch("/api/v1/billing/verify", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        plan_slug: pendingOrder.plan_slug,
        razorpay_order_id: pendingOrder.razorpay_order_id,
        razorpay_payment_id: verifyPaymentId.trim(),
        razorpay_signature: verifySignature.trim(),
      }),
    });

    if (res.ok) {
      setCheckoutBanner("Payment signature verified and subscription activated!");
      setPendingOrder(null);
      setVerifyPaymentId("");
      setVerifySignature("");
      await loadBillingData();
    } else {
      const err = await res.json();
      setCheckoutBanner(`Verification failed: ${err.detail || "Invalid signature"}`);
    }
  };

  return (
    <div className="min-h-screen bg-zinc-950 p-8 text-zinc-100">
      <div className="mx-auto max-w-6xl space-y-8">
        <header className="border-b border-zinc-800 pb-4">
          <h1 className="text-lg font-semibold text-white">
            LUMO Billing, Token Quotas &amp; Subscriptions
          </h1>
          <p className="text-xs text-zinc-400">
            Powered by Razorpay INR Checkout with HMAC-SHA256 Payment Verification
          </p>
        </header>

        {quota && (
          <section className="rounded-xl border border-zinc-800 bg-zinc-900/40 p-6">
            <div className="flex items-center justify-between">
              <div>
                <span className="rounded-full bg-indigo-950 px-3 py-1 text-xs font-semibold text-indigo-300">
                  Current Plan: {quota.plan_name}
                </span>
                <p className="mt-2 text-xs text-zinc-400">
                  Period renews on {new Date(quota.current_period_end).toLocaleDateString()}
                </p>
              </div>
              <div className="text-right font-mono">
                <div className="text-sm font-semibold text-white">
                  {quota.tokens_used_this_period.toLocaleString()} /{" "}
                  {quota.monthly_token_quota.toLocaleString()} tokens
                </div>
                <div className="text-xs text-emerald-400">
                  {quota.tokens_remaining.toLocaleString()} tokens remaining ({quota.utilization_pct}%)
                </div>
              </div>
            </div>

            <div className="mt-4 h-2.5 w-full overflow-hidden rounded-full bg-zinc-800">
              <div
                className={`h-full transition-all ${
                  quota.quota_exceeded ? "bg-red-500" : "bg-indigo-500"
                }`}
                style={{ width: `${Math.min(100, quota.utilization_pct)}%` }}
              />
            </div>
          </section>
        )}

        {checkoutBanner && (
          <div className="rounded-xl border border-emerald-800 bg-emerald-950/30 p-4 text-xs text-emerald-300">
            {checkoutBanner}
          </div>
        )}

        {pendingOrder && (
          <section className="rounded-xl border border-indigo-800/80 bg-zinc-900/50 p-6">
            <h2 className="mb-3 text-sm font-semibold text-white">
              Verify Razorpay Payment Signature (Order: <code>{pendingOrder.razorpay_order_id}</code>)
            </h2>
            <form onSubmit={handleVerifyPayment} className="grid grid-cols-1 gap-3 md:grid-cols-3">
              <input
                type="text"
                required
                value={verifyPaymentId}
                onChange={(e) => setVerifyPaymentId(e.target.value)}
                placeholder="Razorpay Payment ID (pay_...)"
                className="rounded-lg border border-zinc-800 bg-zinc-950 px-3 py-2 font-mono text-xs text-white"
              />
              <input
                type="text"
                required
                value={verifySignature}
                onChange={(e) => setVerifySignature(e.target.value)}
                placeholder="HMAC-SHA256 Signature (64 hex chars)"
                className="rounded-lg border border-zinc-800 bg-zinc-950 px-3 py-2 font-mono text-xs text-white"
              />
              <button
                type="submit"
                className="rounded-lg bg-emerald-600 px-4 py-2 text-xs font-semibold text-white hover:bg-emerald-500"
              >
                Verify &amp; Activate Subscription
              </button>
            </form>
          </section>
        )}

        <section className="grid grid-cols-1 gap-6 md:grid-cols-3">
          {plans.map((plan) => {
            const isCurrent = quota?.plan_slug === plan.slug;
            const rupees = plan.price_inr_paise / 100;

            return (
              <div
                key={plan.id}
                className={`flex flex-col justify-between rounded-2xl border p-6 ${
                  isCurrent
                    ? "border-indigo-500 bg-indigo-950/15"
                    : "border-zinc-800 bg-zinc-900/30"
                }`}
              >
                <div>
                  <h3 className="text-base font-semibold text-white">{plan.name}</h3>
                  <div className="mt-3 flex items-baseline gap-1">
                    <span className="text-2xl font-bold text-white">
                      ₹{rupees.toLocaleString("en-IN")}
                    </span>
                    <span className="text-xs text-zinc-400">/ month</span>
                  </div>
                  <p className="mt-3 text-xs text-zinc-300">
                    Monthly Quota:{" "}
                    <strong className="font-mono text-indigo-300">
                      {(plan.monthly_token_quota / 1_000_000).toFixed(1)}M tokens
                    </strong>
                  </p>
                </div>

                <div className="mt-6">
                  {plan.slug === "free" ? (
                    <button
                      type="button"
                      disabled
                      className="w-full rounded-xl border border-zinc-800 py-2.5 text-xs font-medium text-zinc-500"
                    >
                      {isCurrent ? "Current Default Tier" : "Included Free Tier"}
                    </button>
                  ) : (
                    <button
                      type="button"
                      disabled={isCurrent || processingPlan === plan.slug}
                      onClick={() => void handleStartCheckout(plan.slug as "pro" | "enterprise")}
                      className="w-full rounded-xl bg-indigo-600 py-2.5 text-xs font-semibold text-white hover:bg-indigo-500 disabled:opacity-40"
                    >
                      {isCurrent
                        ? "Active Plan"
                        : processingPlan === plan.slug
                        ? "Initializing Razorpay..."
                        : `Upgrade to ${plan.name}`}
                    </button>
                  )}
                </div>
              </div>
            );
          })}
        </section>

        <section className="rounded-xl border border-zinc-800 bg-zinc-900/40 p-6">
          <h2 className="mb-4 text-sm font-semibold text-white">Billing &amp; Invoice History</h2>
          <table className="w-full text-left text-xs">
            <thead className="border-b border-zinc-800 text-zinc-400">
              <tr>
                <th className="py-2">Invoice ID</th>
                <th className="py-2">Razorpay Payment ID</th>
                <th className="py-2">Amount (INR)</th>
                <th className="py-2">Status</th>
                <th className="py-2 text-right">Date</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-zinc-800/70">
              {invoices.map((inv) => (
                <tr key={inv.id}>
                  <td className="py-3 font-mono text-zinc-300">{inv.id.slice(0, 8)}...</td>
                  <td className="py-3 font-mono text-zinc-400">
                    {inv.razorpay_payment_id || "N/A"}
                  </td>
                  <td className="py-3 font-mono text-white">
                    ₹{(inv.amount_inr_paise / 100).toLocaleString("en-IN")}
                  </td>
                  <td className="py-3">
                    <span className="rounded-full bg-emerald-950 px-2.5 py-0.5 text-[11px] text-emerald-400">
                      {inv.status}
                    </span>
                  </td>
                  <td className="py-3 text-right text-zinc-400">
                    {new Date(inv.issued_at).toLocaleDateString()}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
      </div>
    </div>
  );
};
