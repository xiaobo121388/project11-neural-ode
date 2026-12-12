# Repeat run on 13 December 2026

We used the README reproduction commands in a separate output directory.
Both networks trained for 200 epochs with seed 42. The resulting evaluation.json
matched the published file byte for byte (SHA-256
b0670497f7cdd0cb3113215497582acede5858047bba9995ab8db95f296e26a3).

The 50-epoch benchmark used a separate timing loop. Slide 9 compares the
original medians in results/ with the repeat medians in this directory.
The CSV files contain all five measured trials for each implementation.
The parity check compares the first eight examples before timing.

The updated default suite passed 14 unit and 5 integration tests.
The core-only suite passed 12 unit and 5 integration tests.
The historical verification.json in the parent directory records the original run.
