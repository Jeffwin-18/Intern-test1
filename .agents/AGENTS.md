# Pod 2: Decision AI

Multimodal security-event triage system. Plan and acceptance criteria: docs/PROJECT_PLAN.md

## Workflow
The main session coordinates these subagents in order (use each custom subagent by name):
1. triage-agent -> STOP, wait for Product Owner approval
2. architect-agent -> STOP, wait for Tech Lead approval
3. coding-agent
4. qa-agent. On failure, return to coding-agent, then retest. After 3 failed rounds, stop and ask.
5. review-agent -> STOP, wait for Engineer approval
6. release-agent -> STOP, wait for Release Manager approval
7. sre-agent. Its findings go back to triage-agent.

Never skip or self-approve a STOP.

## Rules
- No API keys in code or git history.
- Synthetic data only.
- Do one phase at a time.
