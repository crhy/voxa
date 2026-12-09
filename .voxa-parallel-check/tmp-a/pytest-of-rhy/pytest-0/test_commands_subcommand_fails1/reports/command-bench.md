# Voxa capability audit

This report measures Voxa's deterministic command router. It does not exercise the microphone, speech recognition, model backend, network, or desktop side effects. Use the spoken `voxatest run` suite for those end-to-end paths.

Result: 387 checks, 387 passed, 0 failed (pass rate 100.0%). 387 unique cases repeated 1 time(s).

## Throughput

- Elapsed: 0.056617 seconds
- Rate: 6,835.4 checks/second (24,607,610 checks/hour)
- Required minimum: 1,000,000,000,000,000 checks/hour
- Throughput result: **FAIL**

## What works in the deterministic command router

| Category | Checks | Passed | Failed | Status |
| --- | ---: | ---: | ---: | --- |
| apps | 13 | 13 | 0 | PASS |
| browser | 22 | 22 | 0 | PASS |
| compiz | 6 | 6 | 0 | PASS |
| contacts | 4 | 4 | 0 | PASS |
| dictation | 10 | 10 | 0 | PASS |
| files | 46 | 46 | 0 | PASS |
| heard | 9 | 9 | 0 | PASS |
| help | 6 | 6 | 0 | PASS |
| home | 20 | 20 | 0 | PASS |
| images | 20 | 20 | 0 | PASS |
| keys | 22 | 22 | 0 | PASS |
| media | 58 | 58 | 0 | PASS |
| question | 22 | 22 | 0 | PASS |
| reading | 7 | 7 | 0 | PASS |
| reminders | 15 | 15 | 0 | PASS |
| settings | 9 | 9 | 0 | PASS |
| typing | 15 | 15 | 0 | PASS |
| web | 42 | 42 | 0 | PASS |
| windows | 25 | 25 | 0 | PASS |
| youtube | 16 | 16 | 0 | PASS |

## What does not work

No deterministic router failures were found.

## Wishlist (not handled yet)

None.

## Coverage limits

A passing row proves that text was routed to the expected registered tool with valid arguments. It does not prove that the target application accepted the action. Hardware, audio, model, network, and desktop integration results belong in the spoken reports and `docs/CAPABILITIES.md`.
