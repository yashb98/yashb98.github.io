---
title: "How a 4.34-second delay fell outside the slowest 5%"
summary: "An agent waited 4.34 seconds longer for its final reply to start. It ranked fifth slowest in all four replays on my GB10."
date: "2027-01-01"
tags: ["sglang", "inference", "latency"]
---

I sorted 51 requests by how long they waited for the first piece of the model’s reply. The four longest waits had all gone down. The fifth had gone from 1.415 seconds to 5.751.

This was the second of four replays on my GB10. I was trying to get more work through one GPU while four coding agents took turns calling a model. I’d set myself a limit before running the test. If the new scheduler made any turn wait an extra 150 milliseconds or more, I wanted to know about it.

I compared each turn with its counterpart under the old scheduling rule. The same agent’s last turn had the biggest increase every time, **4.34 seconds on average**. I’ll call that agent A. Later, I went back to the logs to see if I could have found A just by inspecting the slowest 5% of requests.

<figure class="wait-figure" id="figure-1"><div class="timer-controls" hidden><strong>Replay</strong>
<button type="button" data-pass="1" aria-pressed="false">1</button>
<button type="button" data-pass="2" aria-pressed="true">2</button>
<button type="button" data-pass="3" aria-pressed="false">3</button>
<button type="button" data-pass="4" aria-pressed="false">4</button></div><div class="wait-panel" aria-live="polite">
<div id="pass1" hidden><picture>
<source media="(max-width: 570px)" srcset="../assets/slowest-five-percent/replay-1-small.svg">
<img src="../assets/slowest-five-percent/replay-1.svg" alt="Replay 1. Signed changes for all 51 turns ranked under mixed. A at rank five waited 4.355 seconds longer and B at rank 49 waited 4.851 seconds less.">
</picture>
<div class="wait-caption"><b>Figure 1.</b> Replay 1. A waited 4.355 s longer and B waited 4.851 s less. Each dot is one turn. I ranked them by wait under the new rule (mixed). Above zero means a longer wait than under the old rule (oldest first). The shaded strip covers the three longest waits.</div></div>
<div id="pass2"><picture>
<source media="(max-width: 570px)" srcset="../assets/slowest-five-percent/replay-2-small.svg">
<img src="../assets/slowest-five-percent/replay-2.svg" alt="Replay 2. Signed changes for all 51 turns ranked under mixed. A at rank five waited 4.336 seconds longer and B at rank 49 waited 4.975 seconds less.">
</picture>
<div class="wait-caption"><b>Figure 1.</b> Replay 2. A waited 4.336 s longer and B waited 4.975 s less. Each dot is one turn. I ranked them by wait under the new rule (mixed). Above zero means a longer wait than under the old rule (oldest first). The shaded strip covers the three longest waits.</div></div>
<div id="pass3" hidden><picture>
<source media="(max-width: 570px)" srcset="../assets/slowest-five-percent/replay-3-small.svg">
<img src="../assets/slowest-five-percent/replay-3.svg" alt="Replay 3. Signed changes for all 51 turns ranked under mixed. A at rank five waited 4.439 seconds longer and B at rank 49 waited 4.878 seconds less.">
</picture>
<div class="wait-caption"><b>Figure 1.</b> Replay 3. A waited 4.439 s longer and B waited 4.878 s less. Each dot is one turn. I ranked them by wait under the new rule (mixed). Above zero means a longer wait than under the old rule (oldest first). The shaded strip covers the three longest waits.</div></div>
<div id="pass4" hidden><picture>
<source media="(max-width: 570px)" srcset="../assets/slowest-five-percent/replay-4-small.svg">
<img src="../assets/slowest-five-percent/replay-4.svg" alt="Replay 4. Signed changes for all 51 turns ranked under mixed. A at rank five waited 4.232 seconds longer and B at rank 49 waited 4.936 seconds less.">
</picture>
<div class="wait-caption"><b>Figure 1.</b> Replay 4. A waited 4.232 s longer and B waited 4.936 s less. Each dot is one turn. I ranked them by wait under the new rule (mixed). Above zero means a longer wait than under the old rule (oldest first). The shaded strip covers the three longest waits.</div></div></div>
</figure>

For 51 turns, I rounded 5% up to three. A came fifth every time. The 51 turns came from three separate groups of four agents. Even in A’s own group, it came second out of 17. The same rule would have picked just one.

## How two agents swapped places

B had the biggest drop in waiting time. I pulled up both agents’ timestamps for replay two. A’s tool took 2.168 seconds and B’s took 340 milliseconds under both rules. What changed was when each agent finished its previous reply and started the tool.

My program sent at most two requests at a time to SGLang, the software serving the model. The old rule gave the next slot to whoever had waited longest. The new one factored in prompt length and tried to keep useful conversation history in GPU memory. I also let SGLang read a new prompt while writing another reply. I’ll call this setup *mixed*.

<figure class="wait-figure" id="figure-2"><div class="wait-panel"><picture>
<source media="(max-width: 570px)" srcset="../assets/slowest-five-percent/arrivals-small.svg">
<img src="../assets/slowest-five-percent/arrivals.svg" alt="Seconds from the start of replay two’s four-agent group. Oldest first, A at 24.512 seconds then B at 24.575. Mixed, B at 24.401 then A at 24.429.">
</picture>
<figcaption><b>Figure 2.</b> When the two tools finished in replay two, in seconds from the start of this group. Both rows show the same 280 ms window.</figcaption></div>
</figure>

A came back 83 ms earlier under the mixed rule. B came back 174 ms earlier. That was enough to reverse their order.

By the time A was ready, B had held the last free slot for 26 ms. Both slots stayed busy for another 4.999 seconds. At that point, putting A first in the queue wouldn’t have helped.

<div class="wait-log" aria-label="Replay two, mixed. Time relative to A becoming ready">
<div><span class="time">−26 ms</span><span>B takes the last slot</span></div>
<div><span class="time">0 ms</span><span>A is ready</span></div>
<div><span class="time">+4,999 ms</span><span>B finishes, freeing a slot</span></div>
<div><span class="time">+5,001 ms</span><span>My program sends A’s request</span></div>
<div><span class="time">+5,751 ms</span><span>A receives its first token</span></div></div>

B’s own wait fell from 5.111 seconds to 0.136. It went from fifth slowest to 49th. Looking at the three longest waits under either rule would have missed both sides of that exchange.

## The queue was in my code

I’d logged two timestamps that I could use to start the timer. One was when the tool finished. The other was when my program actually sent the request to SGLang.

<figure class="wait-figure" id="figure-3"><div class="wait-panel"><div class="timer-controls" hidden><strong>Start timer at</strong>
<button type="button" data-clock="ready" aria-pressed="true">Tool return</button>
<button type="button" data-clock="sent" aria-pressed="false">Request sent</button></div><div class="clock" aria-live="polite">
<div class="key"><span>Oldest first</span><b data-ready="1.413 s" data-sent="758 ms">1.413 s</b></div><div class="bar" aria-hidden="true"><span class="q" style="--q:10.9121719956398%"></span><span class="s" style="--s:12.631727020939191%"></span></div>
<div class="key"><span>Mixed</span><b data-ready="5.753 s" data-sent="749 ms">5.753 s</b></div><div class="bar" aria-hidden="true"><span class="q" style="--q:83.40029469951988%"></span><span class="s" style="--s:12.484863962978125%"></span></div><div class="legend"><span class="ql">Before sending</span><span>From send to first token</span></div></div>
<figcaption><b>Figure 3.</b> A’s last turn, averaged over all four replays. The bars use a six-second scale.</figcaption></div>
</figure>

If I started the timer when I sent the request, A’s first token arrived about 9 ms sooner on average. I’d have been looking for a four-second slowdown in a part of the system that got slightly faster. A had already spent an extra 4.35 seconds waiting in my queue.

What about p95, the time by which roughly 95% of turns had received their first token? Including the queue, it got worse in three replays. In replay two it fell from 6.692 to 6.444 seconds. The same three turns were still the slowest.

## What I’d keep in the benchmark

I’d keep p95 alongside a comparison of individual turns. Here’s a shortened version of the check. I first account for missing, duplicate, failed or cancelled requests. Each key identifies a replay, workload, session and turn. Both dictionaries hold waits in milliseconds from ready to first token.

~~~python
if oldest.keys() != mixed.keys():
    raise ValueError("Unmatched turns")

delays = [(mixed[k] - oldest[k], k) for k in oldest]
late = [(ms, k) for ms, k in delays if ms >= 150]
late.sort(reverse=True)
~~~

Across four repeats of the same 51 turns, I found 16 delays of at least 150 ms in 204 comparisons. **Thirteen of those 16 fell outside both schedulers’ shortlists.**

## Replaying the workload

<figure class="wait-figure" id="replay-summary"><table><thead>
<tr><th>Replay</th><th>A’s rank<br>old → new</th><th>A’s extra<br>wait</th><th>Delays<br>≥150 ms</th><th>Outside<br>both lists</th></tr></thead><tbody>
<tr><td>1</td><td>29 → 5</td><td class="diff">+4.355 s</td><td>5</td><td>4</td></tr>
<tr><td>2</td><td>30 → 5</td><td class="diff">+4.336 s</td><td>1</td><td>1</td></tr>
<tr><td>3</td><td>29 → 5</td><td class="diff">+4.439 s</td><td>5</td><td>4</td></tr>
<tr><td>4</td><td>29 → 5</td><td class="diff">+4.232 s</td><td>5</td><td>4</td></tr></tbody></table>
<figcaption>Rank 1 is the longest wait. Each list contains the three longest waits out of 51 under one rule. A delay means the same turn waited at least 150 ms longer under the mixed rule.</figcaption>
</figure>

I tried one more way of running this comparison. I gave both schedulers the same timetable for returning requests. In that test A got the slot before B in all four replays under the mixed rule.

A fixed timetable is useful when I want to give two servers the same traffic. Here it also took away one way the scheduler could affect the next request. Finishing a reply earlier could no longer bring the next tool result forward.

I used SGLang 0.5.19 and Qwen3-0.6B in BF16 on one NVIDIA GB10. I compared two of the three configurations I tested. Each replay covered 12 jobs. All 51 turns completed every time, with no failures, cancellations or exclusions.

I took prompt lengths, reply lengths and tool timings from [TRIE](https://www.appliedcompute.com/research/inference-benchmark) and [TraceLab](https://github.com/uw-syfi/TraceLab), with synthetic prompts and fixed output tokens. Including tool waits, throughput rose from 86.25 to 91.61 tokens per second. I changed scheduling and prompt processing together, so I can’t attribute that 6.22% gain to either change alone.

The next thing I’d change is the fixed reply length. If the model chose when to stop writing, how often would B still get there first?
