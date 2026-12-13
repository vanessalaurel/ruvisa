# Ruvisa chat agent skills

Skills are markdown playbooks under `agent/skills/<name>/SKILL.md`. Each turn:

1. `loader.select_skills(user_message)` picks 0–2 skills.
2. `prompts.build_system_prompt(skill_ids)` = **core** + **tool catalog** + loaded skills.
3. `graph.invoke_agent` builds the LangGraph agent with that system prompt.

## Skills

| Folder | Status |
|--------|--------|
| `post-scan-journey` | Done — scan progress, outcomes, adaptive recs |
| `routine-builder` | Done — full 5-step routine |
| `brand-concierge` | Done — one-brand recommend + explain |
| `product-versus` | Done — two-product compare |
| `trends-discovery` | Done — social/web trends → catalog tie-in |
| `catalog-shopper` | **Your turn** — finish `SKILL.md` from the template |

## Add or edit a skill

1. Create `agent/skills/my-skill/SKILL.md` with YAML frontmatter (`name`, `description`).
2. Add `my-skill` to `SKILL_IDS` and routing rules in `loader.py`.
3. Chat and check logs: `RUVISA_LOG_SKILLS=1` logs selected skills (see `graph.py`).

## Evals

Tag tasks in `evals/agent/tasks.jsonl` with `"skills": ["product-versus"]` when you add skill-aware evals later.