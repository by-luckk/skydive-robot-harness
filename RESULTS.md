# Skydive × RoboDojo | Fixed-layout retests

Latest complete retest per task, seed 0 and layout 0. Each task links to the original desktop commands and the requests the simulator received.

| Task | Profile | Passed | Points | Submits | Steps / limit | Wall time (s) |
|---|---|---|---:|---:|---:|---:|
| [general_pickup](reference/general_pickup/turns.csv) | v1 | Yes | 100 | 8 | 130 / 200 | 30.355 |
| [stack_blocks](reference/stack_blocks/turns.csv) | v1 | Yes | 100 | 25 | 381 / 550 | 75.675 |
| [press_by_number](reference/press_by_number/turns.csv) | v3 | Yes | 100 | 19 | 570 / 700 | 67.866 |
| [stack_bowls](reference/stack_bowls/turns.csv) | v6 | Yes | 100 | 21 | 460 / 800 | 63.094 |
| [hang_mugs](reference/hang_mugs/turns.csv) | v6 | No | 15 | 50 | 800 / 800 | 321.026 |
| [deposit_coin](reference/deposit_coin/turns.csv) | v7 | No | 20 | 24 | 300 / 300 | 82.538 |
| [push_T](reference/push_T/turns.csv) | v8 | Yes | 100 | 22 | 303 / 600 | 71.861 |
| [swap_blocks](reference/swap_blocks/turns.csv) | v7 | Yes | 100 | 28 | 470 / 700 | 63.527 |
| [insert_tubes](reference/insert_tubes/turns.csv) | v8 | Yes | 100 | 18 | 459 / 500 | 74.883 |
| [put_bottles_into_dustbin](reference/put_bottles_into_dustbin/turns.csv) | v8 | No | 0 | 21 | 642 / 700 | 140.694 |
| **Total** | | **7/10** | **735/1000** | **236** | | **991.519** |

Median ready-to-submit interval across 226 noninitial turns: **1.429 s**.
Median action round trip across 192 returned observations: **1.520 s**.

Read the [protocol and limitations](README.md#protocol) before comparing with a new run. A partial score does not count as a pass.

## Historical failures

The [full history](reference/history.csv) has 21 complete episodes, including first attempts and superseded retries. 12 failed. This is a separate denominator from the table above. A step limit takes precedence when both limits apply.

- Step budget reached: 7
- Submission budget reached: 1
- DONE without success: 2
- Stopped early: 2
