from datetime import datetime, timezone
import uuid
import pytest

from app.schemas.billing import SubscriptionPlanOut
from app.services.billing_service import (
    LumoBillingService,
    SignatureVerificationError,
)

def test_razorpay_payment_hmac_sha256_verification():
    secret = "test_razorpay_key_secret_123"
    order_id = "order_P9xLmK123456"
    payment_id = "pay_Q8yNnJ654321"

    valid_sig = LumoBillingService.compute_payment_signature(
        order_id=order_id, payment_id=payment_id, secret=secret
    )
    assert len(valid_sig) == 64

    assert (
        LumoBillingService.verify_payment_signature(
            order_id=order_id,
            payment_id=payment_id,
            provided_signature=valid_sig,
            secret=secret,
        )
        is True
    )

    with pytest.raises(SignatureVerificationError, match="Invalid Razorpay payment signature"):
        LumoBillingService.verify_payment_signature(
            order_id=order_id,
            payment_id=payment_id,
            provided_signature="0" * 64,
            secret=secret,
        )

def test_razorpay_webhook_signature_verification():
    webhook_secret = "whsec_lumo_test_secret"
    raw_payload = b'{"event":"payment.captured","payload":{"payment":{"entity":{"id":"pay_123"}}}}'

    import hashlib
    import hmac

    sig = hmac.new(webhook_secret.encode("utf-8"), raw_payload, hashlib.sha256).hexdigest()
    assert LumoBillingService.verify_webhook_signature(raw_payload, sig, webhook_secret) is True

    with pytest.raises(SignatureVerificationError, match="Invalid Razorpay webhook signature"):
        LumoBillingService.verify_webhook_signature(raw_payload, "bad_signature", webhook_secret)

def test_subscription_plan_inr_paise_conversion():
    plan = SubscriptionPlanOut(
        id=uuid.uuid4(),
        slug="pro",
        name="LUMO Pro",
        price_inr_paise=99900,
        monthly_token_quota=10_000_000,
        created_at=datetime.now(timezone.utc),
    )
    assert plan.price_inr_rupees == 999.00
