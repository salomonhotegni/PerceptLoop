# Persistent scene memory · Milestone 10

## Explore the local example

Use the project environment from PowerShell. The example is a scripted desk with four objects. The source clock includes a jump of about one hour. No camera or downloaded model is needed for this example.

```powershell
Set-Location -LiteralPath 'C:\Users\shote\Documents\PerceptLoop'
$pl = '.\.venv\Scripts\perceptloop.exe'
$db = 'runs/scene10/example/desk.sqlite'
Start-Process 'runs/scene10/example/scene.html'
& $pl scene --db $db --question 'Where was my backpack last seen?'
& $pl scene --db $db --kind moved --limit 10
& $pl scene --db $db --kind missing --label backpack
& $pl scene --db $db --id 4 --limit 5
```

To regenerate in a fresh directory, run `.\.venv\Scripts\python.exe scripts/scene_demo.py runs/my-desk-example`. Substitute that directory in the examples. The HTML snapshot stays usable after the database's retention period ends.

## Collect and query a scene

Keep one file per physical scene and appearance mode. These commands create a local memory database. Press Q or Esc to end capture before exporting.

```powershell
New-Item -ItemType Directory -Force private | Out-Null
$db = 'private/room.sqlite'
& $pl run --source webcam --policy resource --budget-hz 6 --async-inference --flow --db $db --long-reid-hours 2 --warmup 5
& $pl scene --db $db --limit 100 --html private/room.html
Start-Process 'private/room.html'
& $pl recall --db $db --history --limit 20
```

The scene command returns JSON by default. Choose a new filename for each export. Use the session ID from recall with `--session SESSION_ID --at 12.5` for the latest matching update at or before 12.5 source seconds. Source clocks restart each session. UTC values describe processing time. A label or ID alone selects measured events. Adding an event kind also allows missing or lost events. A matching update includes context from co-observed objects. Look for selected nodes and their relative_to entries. The fixed question pattern “Where was my backpack last seen?” accepts other detector labels, including multiword labels. It does not recognize ownership or arbitrary language. An empty array means no retained match.

**Limits and privacy.** The graph uses 2D image coordinates. Containment and overlap describe rectangles. They do not establish physical support, distance or current presence. Queries return at most 1,000 updates and reject more than 10,000 events. Pair generation uses the first 32 measurements per update and flags truncation. History eviction can remove earlier context. Recall may still have the latest object row. HTML files contain labels, locations, identifiers, times and confidence. They contain no descriptor vectors or raw imagery. Exports remain separate after forget or expiry. Keep private exports in the ignored private directory. Existing person exclusions apply.

## Evidence and evaluation

Movement uses consecutive measured boxes with IoU below 0.5. Two full-frame detector misses on a linked track can produce one missing event. Skips and crop misses cannot trigger this event. An observed return to the same position can produce recovered. Track loss, misses and session shutdown do not prove physical disappearance.

Long-gap matching is off by default. Beyond the short window, the optional hour limit is subject to expiry and capacity. Within a session the gap uses source time. Across restarts it uses elapsed wall time. A proposal needs at least three stored hits, same class, prior and current confidence of at least 0.75, similarity at least 0.96 and a runner-up margin of at least 0.12. Competing claims remain ambiguous. A long_return is a tentative link. Color alone may confuse similar objects.

The scripted example yielded 13 updates and 49 events, including a moved cup, missing backpack and tentative returns. A separate SSDLite320 FP32 replay of the DAVIS sheep clip on the RTX 500 Ada processed 68 frames with 23 detector calls, 22 retained updates and 16 pair observations. Counts describe pipeline behavior and do not measure correctness of the detected relationships.

The [retrieval protocol](scientific_evaluation.md) was repeated with a simulated 3,600-second source gap and a two-hour window. Both modes covered 8 of 12 pairs. Color linked 1 of 8 positive returns and hybrid linked 0 of 8. Neither merged any of the four negative pairs. The small test and incomplete detection coverage limit interpretation. These are imposed gaps between windows in existing videos. Actual hour-long changes in lighting, viewpoint and clutter remain untested.

```powershell
.\.venv\Scripts\python.exe scripts/retrieval.py runs/davis5 --long-gap --output runs/long-replay.json
```
