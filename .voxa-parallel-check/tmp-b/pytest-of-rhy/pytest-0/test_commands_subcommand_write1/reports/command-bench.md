# Voxa capability audit

This report measures Voxa's deterministic command router. It does not exercise the microphone, speech recognition, model backend, network, or desktop side effects. Use the spoken `voxatest run` suite for those end-to-end paths.

Result: 774 checks, 774 passed, 0 failed (pass rate 100.0%). 387 unique cases repeated 2 time(s).

## Throughput

- Elapsed: 0.114089 seconds
- Rate: 6,784.2 checks/second (24,423,114 checks/hour)
- Required minimum: 1,000 checks/hour
- Throughput result: **PASS**

## What works in the deterministic command router

| Category | Checks | Passed | Failed | Status |
| --- | ---: | ---: | ---: | --- |
| apps | 26 | 26 | 0 | PASS |
| browser | 44 | 44 | 0 | PASS |
| compiz | 12 | 12 | 0 | PASS |
| contacts | 8 | 8 | 0 | PASS |
| dictation | 20 | 20 | 0 | PASS |
| files | 92 | 92 | 0 | PASS |
| heard | 18 | 18 | 0 | PASS |
| help | 12 | 12 | 0 | PASS |
| home | 40 | 40 | 0 | PASS |
| images | 40 | 40 | 0 | PASS |
| keys | 44 | 44 | 0 | PASS |
| media | 116 | 116 | 0 | PASS |
| question | 44 | 44 | 0 | PASS |
| reading | 14 | 14 | 0 | PASS |
| reminders | 30 | 30 | 0 | PASS |
| settings | 18 | 18 | 0 | PASS |
| typing | 30 | 30 | 0 | PASS |
| web | 84 | 84 | 0 | PASS |
| windows | 50 | 50 | 0 | PASS |
| youtube | 32 | 32 | 0 | PASS |

## What does not work

No deterministic router failures were found.

## Wishlist (not handled yet)

None.

## Coverage limits

A passing row proves that text was routed to the expected registered tool with valid arguments. It does not prove that the target application accepted the action. Hardware, audio, model, network, and desktop integration results belong in the spoken reports and `docs/CAPABILITIES.md`.
