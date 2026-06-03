# Mem0 + Claude Opus 4.8 Cross-Session Demo

A simple Streamlit demo that uses real APIs:

- Claude Opus 4.8 through Anthropic's Messages API: `claude-opus-4-8`
- Mem0 Platform through the official REST API

The demo has two sessions and no generated dataset:

1. The app shows the Session 1 message.
2. The app stores that message in Mem0.
3. The app shows the Session 2 message.
4. Session 2 starts with no chat history.
5. The app asks Opus 4.8 once without memory and once with Mem0 retrieval.

Retrieval first uses Mem0 semantic search scoped by `user_id`. If semantic search returns no result, the app falls back to Mem0's scoped memory list for that `user_id` so the cross-session demo remains reliable.

## Run

```bash
python3 -m pip install -r requirements.txt
streamlit run app.py
```

Optional environment variables:

```bash
export ANTHROPIC_API_KEY="sk-ant-..."
export MEM0_API_KEY="m0-..."
```

The app also reads a local `.env` file if present.
API keys and generated demo identity values are backend-only and are not shown in the UI.
