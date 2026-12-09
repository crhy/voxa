# Voxa capability audit

This report measures Voxa's deterministic command router. It does not exercise the microphone, speech recognition, model backend, network, or desktop side effects. Use the spoken `voxatest run` suite for those end-to-end paths.

Result: 10 checks, 0 passed, 10 failed (pass rate 0.0%). 1 unique cases repeated 10 time(s).

## Throughput

- Elapsed: 0.001935 seconds
- Rate: 5,168.2 checks/second (18,605,431 checks/hour)
- Required minimum: 1,000 checks/hour
- Throughput result: **PASS**

## What works in the deterministic command router

| Category | Checks | Passed | Failed | Status |
| --- | ---: | ---: | ---: | --- |
| web | 10 | 0 | 10 | FAIL |

## What does not work

| id | say | problem |
| --- | --- | --- |
| bad-1 | open gmail | expected open_app, got open_site |

## Wishlist (not handled yet)

None.

## Coverage limits

A passing row proves that text was routed to the expected registered tool with valid arguments. It does not prove that the target application accepted the action. Hardware, audio, model, network, and desktop integration results belong in the spoken reports and `docs/CAPABILITIES.md`.
