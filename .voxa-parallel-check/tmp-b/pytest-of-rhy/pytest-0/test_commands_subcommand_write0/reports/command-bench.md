# Voxa capability audit

This report measures Voxa's deterministic command router. It does not exercise the microphone, speech recognition, model backend, network, or desktop side effects. Use the spoken `voxatest run` suite for those end-to-end paths.

Result: 3870 checks, 3870 passed, 0 failed (pass rate 100.0%). 387 unique cases repeated 10 time(s).

## Throughput

- Elapsed: 0.570333 seconds
- Rate: 6,785.5 checks/second (24,427,837 checks/hour)
- Required minimum: 1,000 checks/hour
- Throughput result: **PASS**

## What works in the deterministic command router

| Category | Checks | Passed | Failed | Status |
| --- | ---: | ---: | ---: | --- |
| apps | 130 | 130 | 0 | PASS |
| browser | 220 | 220 | 0 | PASS |
| compiz | 60 | 60 | 0 | PASS |
| contacts | 40 | 40 | 0 | PASS |
| dictation | 100 | 100 | 0 | PASS |
| files | 460 | 460 | 0 | PASS |
| heard | 90 | 90 | 0 | PASS |
| help | 60 | 60 | 0 | PASS |
| home | 200 | 200 | 0 | PASS |
| images | 200 | 200 | 0 | PASS |
| keys | 220 | 220 | 0 | PASS |
| media | 580 | 580 | 0 | PASS |
| question | 220 | 220 | 0 | PASS |
| reading | 70 | 70 | 0 | PASS |
| reminders | 150 | 150 | 0 | PASS |
| settings | 90 | 90 | 0 | PASS |
| typing | 150 | 150 | 0 | PASS |
| web | 420 | 420 | 0 | PASS |
| windows | 250 | 250 | 0 | PASS |
| youtube | 160 | 160 | 0 | PASS |

## What does not work

No deterministic router failures were found.

## Wishlist (not handled yet)

None.

## Coverage limits

A passing row proves that text was routed to the expected registered tool with valid arguments. It does not prove that the target application accepted the action. Hardware, audio, model, network, and desktop integration results belong in the spoken reports and `docs/CAPABILITIES.md`.
