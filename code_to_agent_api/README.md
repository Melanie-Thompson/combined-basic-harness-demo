# Code-to-Agent API

Tool package registry and execution server. Publishers create signed tool packages; agent harnesses install and execute them in a sandboxed environment.

Mounted into the harness at `/api`.

## Package Lifecycle

```mermaid
flowchart LR
    P[Publisher] -->|definition.json\nsource.py\nmeta.json| Sign
    Sign[Sign with Ed25519] -->|PackageSignature| Reg[Registry]
    Reg -->|load_all| Load[Harness installs]
    Load -->|PackageManifest| Sandbox[Sandbox executes]
    Sandbox -->|result + effects| Agent[Agent graph]

    subgraph Code-to-Agent API
        Sign
        Reg
    end

    subgraph Harness
        Load
        Sandbox
        Agent
    end
```

## Package Structure

Each package is a directory under `packages/`:

```
packages/
  weather_fetch/
    definition.json   # Tool name, description, inputSchema, capabilities
    source.py         # Callable executed by the sandbox
    meta.json         # Publisher identity, version
```

**definition.json** declares the tool interface:
- `name`, `description`, `inputSchema` (JSON Schema)
- `kind` — `fetch`, `commit`, `processor`, or `gate`
- `placement` — `local` or `remote`
- `capabilities` — declared network/filesystem access
- `requires_confirmation` — if `true`, harness gates execution on user approval

**source.py** exports a callable matching the tool name. The sandbox executes it via `exec()`.

**meta.json** identifies the publisher for signature verification.

## Signing

Packages are signed with Ed25519 keypairs managed by `KeyStore`.

Canonical payload: `SHA-256(definition_json) || SHA-256(source_code)`

The harness verifies signatures at install time. Unsigned packages load with a warning but are not rejected (allows development workflows).

Keys are stored in `keys/` as PEM files: `{publisher}.key` (private), `{publisher}.pub` (public).

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/packages` | List all loaded packages |
| `GET` | `/packages/{name}` | Get full manifest (definition + source + signature) |
| `POST` | `/packages` | Publish a new package |
| `DELETE` | `/packages/{name}` | Remove a package |
| `POST` | `/packages/{name}/execute` | Execute a tool with arguments |
| `POST` | `/keys/{publisher}` | Generate a new Ed25519 keypair |
| `GET` | `/keys/{publisher}` | Get a publisher's public key |
| `GET` | `/keys` | List all publishers |
| `GET` | `/tunnels` | List active tunnel sessions |
| `DELETE` | `/tunnels/{session_id}` | Close a tunnel session |
| `DELETE` | `/sessions/{session_id}/causality` | Reset causality state |
| `GET` | `/health` | Health check with package/publisher/tunnel counts |

## Execution Pipeline

1. **Causality check** — validates tool ordering constraints before execution
2. **Data flow trace** — traces argument provenance from user message and prior tool outputs
3. **Source execution** — runs `source.py` callable with `monitor_effects()` context
4. **Effect reporting** — captures network calls, file access, and other side effects
5. **Result recording** — stores execution result for downstream causality checks

## Key Files

| File | Purpose |
|------|---------|
| `main_api.py` | FastAPI sub-app, all route handlers |
| `api/registry.py` | Package loading, storage, manifest serving |
| `api/signing.py` | Ed25519 key generation, package signing |
| `api/causality.py` | Tool execution ordering validation |
| `api/effect_monitor.py` | Runtime side-effect capture |
| `api/tunnel_auth.py` | Tunnel session authentication middleware |
| `keys/` | Publisher keypairs (PEM) |
| `packages/` | Bundled tool packages |
