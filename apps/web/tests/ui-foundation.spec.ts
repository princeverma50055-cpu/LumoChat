import { test, expect } from "@playwright/test";

test.describe("LUMO Phase 1 — UI Foundation & Design System", () => {
  test("renders official LUMO brand identity and ProjectX Hub ownership", async ({
    page,
  }) => {
    await page.goto("/");
    await expect(page.locator("h1")).toContainText("LUMO");
    await expect(page.locator("h1")).toContainText("Intelligence Without Limits.");
    await expect(page.locator("body")).toContainText("ProjectX Hub");
    await expect(page.locator("body")).toContainText("Prince Verma");
  });

  test("displays honest MODEL NOT CONFIGURED status banner when backend is offline", async ({
    page,
  }) => {
    await page.goto("/");
    const banner = page.getByTestId("lumo-honest-status-banner");
    await expect(banner).toBeVisible();
    await expect(banner).toContainText("MODEL NOT CONFIGURED");
  });

  test("toggles between dark (default) and light themes", async ({ page }) => {
    await page.goto("/");
    const html = page.locator("html");
    await expect(html).toHaveAttribute("data-theme", "dark");

    const toggle = page.getByTestId("lumo-theme-toggle");
    await toggle.click();
    await expect(html).toHaveAttribute("data-theme", "light");
  });

  test("workspace refuses to fabricate AI replies when model is not configured", async ({
    page,
  }) => {
    await page.goto("/workspace?module=chat");
    const textarea = page.locator("#lumo-workspace-prompt");
    await textarea.fill("Hello LUMO, generate a response.");
    await page.getByTestId("workspace-submit-btn").click();

    const rejectionAlert = page.getByTestId("workspace-honest-rejection");
    await expect(rejectionAlert).toBeVisible();
    await expect(rejectionAlert).toContainText("MODEL NOT CONFIGURED");
  });
});
