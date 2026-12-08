# Walkthrough video: script

The video is `avathon_trackA_walkthrough.mp4` (about 3.5 minutes, 1920x1080; not tracked in git, see the link in the main README). Slides: `slides.html` (open with `?s=1` to `?s=12`). The narration is the author's own voice, synthesised from his voice sample; the title slide says so.

## Title

Hi, I'm Divyansh Pandey. This is my Track A submission: a multi-agent system for supply chain disruptions.

## 1. Problem (slide 1)

The problem. A disruption notice comes in as plain text. A supplier, a port or a region is delayed. Someone has to find which open orders are hit, which products will run out before the late delivery, and the cheapest fix for each one: wait, expedite, or switch supplier. And when the notice cannot be trusted, the right answer is to stop and ask a person.

## 1. Why AI, why agents (slide 2)

The hard part is reading. Notices misspell names, point at things indirectly, and state delays as words, weeks or corrections. Everything after the reading is exact arithmetic, so I kept it in code. A rules-only baseline, with no language model, gets twenty-four out of forty right. I chose agents because the number of look-ups depends on the notice, the system spends money, and it has to know when to escalate.

## 2. The design (slide 3)

Here is the design. Three agents, each in its own session. The Signal Monitor reads the notice. The Risk Assessor reads it a second time, and works out which orders are at risk. The Mitigation Planner picks the fix and commits it. They pass typed messages. Plain code validates every hand-off, and a person approves any action that costs more than a set threshold.

## 2. Decision one: framework (slide 4)

Decision one: the framework. I chose the Claude Agent SDK over LangGraph, because skills, hooks and memory are built in. Each agent's procedure is a skill file. Hooks enforce which tools a role may call, and they write the trace. In LangGraph I would have built all three myself. And I am not tied to Claude models. Through an LLM gateway, the same agents can run on Gemini. The other option I considered was the Pi runtime.

## 2. Decisions two and three (slide 5)

Decision two. I sequence the three sessions in Python, and not as a lead agent with subagents. Subagent results come back as free text, and that breaks typed hand-offs. The native pattern is my next step. Decision three. Three agents, not two or four. I tested two as an ablation. And I rejected a fourth checker agent, because plain code caught every tampered hand-off in my tests, at zero model cost.

## Live trace: success path (slide 6)

This is a live trace. A region-wide delay of thirteen days. Five orders are at risk. Two cheap actions are approved automatically, and three go to the human checkpoint.

## Live trace: failure path (slide 7)

And this is the failure path. The reviewer rejects the three costly actions. The system commits only the two approved ones, and reports three orders left without an action.

## 3. Results (slide 8)

Results. On the held-out set, forty notices with a different seed and different wording, all three language-model systems scored forty out of forty. The rules baseline scored nineteen. So here is the honest finding. At this level of task complexity, one agent plus plain code beat the multi-agent design: the same accuracy, at less than half the cost. If the workflow gets more complex, I expect multiple agents to pull ahead, but that is not tested yet. One caveat: the held-out set is synthetic, and it is not fully blind.

## 3. What didn't work (slide 9)

What didn't work as I expected. The Risk Assessor never raised a single challenge, so its value is unmeasured. The plain-code validator did earn its place. On one held-out notice, the Planner chose to wait when expediting was cheaper. The validator rejected the plan, and the revised plan was correct. The main silent failure is a wrong reading that is fully grounded, like quoting an unrelated duration as the delay. Eighteen of twenty such injected faults pass the validator. Only the second reader or the human can catch those.

## 3. Smaller model (slide 10)

I also moved the Signal Monitor to a smaller model. Accuracy on the development set stayed at forty out of forty, and that agent's cost fell from about three dollars to twelve cents.

## 4. With more time (slide 11)

With more time, I would test on real notices labelled by planners, measure how often the second reader catches a wrong reading, and move to a lead agent with subagents. Thank you for watching.
