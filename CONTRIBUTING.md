# Contributing & Engineering Standards — LUMO Platform

**Parent Organization:** ProjectX Hub (`https://projectxhub.in`)  
**Founder & Owner:** Prince Verma  

## 1. Strict Prohibitions

The following are strictly banned from the LUMO repository at all times:
- Hardcoded chatbot answers or fake AI responses.
- Simulated `setTimeout` or fake token streaming in production code.
- Fabricated search results or invented citations.
- Dummy users or fake analytics numbers in the Admin Dashboard.
- Silent fallbacks to external hosted AI APIs.
- Placeholder comments (`// TODO: add logic here`, `...`) in delivered phase files.
- Marking any phase complete before its automated tests pass.

## 2. Honest Status Reporting Standard

Whenever a subsystem is unconfigured or unreachable, API endpoints and UI components must return structured status codes from this canonical list:
- `MODEL NOT CONFIGURED`
- `AI SERVICE UNAVAILABLE`
- `FEATURE NOT YET IMPLEMENTED`
- `PAYMENT PROVIDER NOT CONFIGURED`
- `STORAGE SERVICE UNAVAILABLE`

## 3. Phase Gate Workflow

1. Implement all files scheduled for the current phase.
2. Run `python3 scripts/setup/validate_env.py`.
3. Run the phase acceptance test suite (`pytest`, `playwright`, or phase health scripts).
4. Update `PROJECT_STATUS.md`, `FILE_INVENTORY.md`, `ARCHITECTURE.md`, `DECISIONS.md`, and `IMPLEMENTATION_CHECKLIST.md`.
5. Obtain explicit owner approval before advancing to the next phase.
