import { test, expect } from "@playwright/test";

test.describe("LUMO Chat Workspace", () => {
  test("streams tokens from mock SSE endpoint", async ({ page }) => {
    await page.route("**/api/lumo", async (route) => {
      if (route.request().method() === "POST") {
        const sseBody = [
          'event: token\ndata: {"delta":"Hello "}\n\n',
          'event: token\ndata: {"delta":"from LUMO!"}\n\n',
          "data: [DONE]\n\n",
        ].join("");
        await route.fulfill({
          status: 200,
          contentType: "text/event-stream",
          body: sseBody,
        });
        return;
      }
      await route.continue();
    });

    await page.goto("/chat");
    const input = page.locator("textarea").first();
    await input.fill("Say hello");
    await input.press("Enter");
    await expect(page.getByText("Hello from LUMO!")).toBeVisible({ timeout: 10_000 });
  });

  test("shows honest error banner when model is not configured (503)", async ({ page }) => {
    await page.route("**/api/lumo", async (route) => {
      await route.fulfill({
        status: 503,
        contentType: "application/json",
        body: JSON.stringify({
          status: "MODEL_NOT_CONFIGURED",
          detail: "MODEL_NOT_CONFIGURED — Self-hosted AI model is not configured.",
        }),
      });
    });

    await page.goto("/chat");
    const input = page.locator("textarea").first();
    await input.fill("Test unconfigured");
    await input.press("Enter");
    await expect(page.getByText(/MODEL_NOT_CONFIGURED/i)).toBeVisible({ timeout: 10_000 });
  });
});
