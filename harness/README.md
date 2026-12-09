# Agent Harness

FastAPI server running a LangGraph plan-and-execute AI agent. Serves a custom frontend, loads tool packages from both the bundled `code_to_agent_api` and external `packages/` directories, and mounts the Code-to-Agent API as a sub-app at `/api`.

## Architecture

### LangGraph Agent Flow

```mermaid
stateDiagram-v2
    [*] --> plan
    plan --> check_relevance : tool_calls_pending
    plan --> evaluate : grounded (text response)
    plan --> plan : no tool calls, not grounded (retry)
    plan --> [*] : done / max rounds

    check_relevance --> execute : relevant
    check_relevance --> [*] : blocked (irrelevant)

    execute --> execute : more pending calls
    execute --> plan : all calls done

    evaluate --> [*] : faithful / done
    evaluate --> plan : unfaithful (retry with summarise)
    evaluate --> [*] : prompt leak scrubbed
```

### SSE Event Stream

`POST /agent/chat` returns a server-sent event stream:

```mermaid
sequenceDiagram
    participant Client
    participant Server

    Client->>Server: POST /agent/chat {prompt, image?}
    Server-->>Client: event: conversation_started
    Server-->>Client: event: thinking
    Server-->>Client: event: tool_call {tool, args}
    Server-->>Client: event: workflow_step {step, status}
    Server-->>Client: event: tool_result {tool, result}
    Server-->>Client: event: token {token}
    Server-->>Client: event: confirm_prompt {question, options}
    Server-->>Client: event: blocked {reason, stage}
    Server-->>Client: event: response {text}
    Server-->>Client: event: eval {scores}
```

## Guards

| Guard | Layer | What it catches |
|---|---|---|
| Relevance check | Pre-execution | Tool selection doesn't match user intent |
| Faithfulness check | Post-execution | AI response doesn't reflect tool output |
| Prompt leak detection | Post-execution | Plan/instruction text leaked into response |
| Prompt leak scrub | Event emission | Internal fields stripped from tool result cards |
| Duplicate call guard | Execution | Same tool called twice in one turn |
| Workflow forced tools | Plan node | Every plan step must call a tool (not just emit text) |

## Key Files

| File | Purpose |
|---|---|
| `main.py` | FastAPI app, SSE streaming, OTP auth, eval scoring, Redis/TDA endpoints |
| `AI/graph.py` | LangGraph agent, plan-and-execute nodes, workflow continuation, prompt leak guards |
| `AI/faithfulness.py` | Faithfulness + relevance checking, prompt leak detection and scrubbing |
| `AI/sandbox.py` | Tool execution routing, capability audit, package signature verification |
| `AI/redis_store.py` | Redis connection (with in-memory fallback), session/tool/workflow storage |
| `AI/context.py` | TDA persistent homology context management, conversation clustering |
| `AI/embeddings.py` | Sentence-transformer embeddings for semantic similarity |
| `frontend/` | Vanilla JS/CSS/HTML frontend: chat, log panel, Redis inspector, TDA view, eval dashboard |

## Endpoints

### Chat
- `POST /agent/chat` -- SSE stream for agent interaction (supports `image` field for multimodal)
- `POST /agent/confirm/{pending_id}` -- Approve/deny gated tool calls

### Auth
- `POST /auth/otp/send` -- Send OTP code
- `POST /auth/otp/verify` -- Verify OTP and create session
- `POST /sessions/logout` -- End session

### Tools and Packages
- `GET /tools` -- List loaded tools
- `GET /packages` -- List installed packages
- `POST /packages/install` -- Install a package at runtime
- `DELETE /packages/{name}` -- Discard a package

### Observability
- `GET /logs/stream` -- SSE log stream
- `GET /redis/keys` -- Redis key inspector
- `GET /workflow/log` -- Workflow step log
- `GET /tda/stream` -- TDA topology SSE stream
- `GET /context/tools` -- Tool context store contents

### Eval
- `GET /eval/results` -- Cumulative eval results
- `POST /eval/reset` -- Reset eval accumulator
- `POST /benchmark/run` -- Run synthetic benchmark suite

## Running

```bash
uv run uvicorn harness.main:app --host 127.0.0.1 --port 8000 --reload --env-file .env
```

Requires `OPENROUTER_API_KEY` or `OPENAI_API_KEY` in `.env`. Optional `REDIS_URL` for persistent storage (falls back to in-memory).
