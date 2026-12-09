# SPECIALIST_USER_TEMPLATE

Provides a specialist agent with its assigned task, user profile context, and query.

## Metadata
- Constant: `SPECIALIST_USER_TEMPLATE`
- Target Node: All specialist agents
- Required Variables: `{task_description}`, `{knowledge_level}`, `{risk_tolerance}`, `{user_goals}`, `{user_query}`

## Prompt Template
```text
Task: {task_description}

User Profile & Session Context:
- Knowledge Level: {knowledge_level}
- Risk Tolerance: {risk_tolerance}
- Stated Goals: {user_goals}

User Query: {user_query}
```
