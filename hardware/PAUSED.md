# Phase 7A.1 interruption log

Power outage on 27 December 2026. The owner requested an immediate pause, then explicitly authorized a fresh run when AC power returned.

The [interruption record](../transfer/bench/trials/20261227T072915088981Z/RERUN_REQUIRED.json) overrides the incomplete session's running status. The controller exited with code 130. All 33 started jobs require re-execution on stable AC. The remaining 91 jobs never started. Preserve this session unchanged and exclude it from comparisons.

The replacement run began at 13:16 IST in session `20261227T074629027545Z`. Mains reported online, the battery was charging, and the RTX 2050 was idle with a reported limit of 55 W. The earlier battery session reported 35 W. No earlier samples entered the new session.
