# DIIAI-19: Create an Agent using AgentScope

A minimal assistant agent built with **AgentScope (`2.0.12`)** and Google Gemini, demonstrating environment-based API key loading, structured error handling, and AgentScope's core abstractions.

## AgentScope Core Architecture

In AgentScope `2.0.12`, an agent interaction is built from five core components:

1. **Model (`GeminiChatModel`)**: Wraps the LLM provider SDK (`google-genai`) behind a unified async `ChatModelBase` interface using `GeminiCredential`.
2. **Formatter (`GeminiChatFormatter`)**: Converts AgentScope `Msg` objects and tool schemas into the provider-specific request format expected by the Gemini API.
3. **Memory / State (`AgentState`)**: Stores the active conversation history (`context: list[Msg]`), compressed `summary`, and per-reply execution state in memory across turns.
4. **Message (`Msg` / `UserMsg`)**: Standardized message envelope carrying sender `name`, `role` (`"user"`, `"assistant"`, `"system"`), structured `content` blocks (`TextBlock`, `ToolCallBlock`, etc.), and metadata.
5. **Agent (`Agent` with `ReActConfig`)**: Orchestrates the reasoning-acting loop (`_reasoning` and `_acting`), combines the system prompt with in-memory `AgentState` context, invokes the `Model`, and returns the final `Msg` reply.

## Setup

1. Install dependencies (Python 3.10+):
   ```bash
   pip install -r DIIAI-19/requirements.txt
   ```

2. Create a `.env` file from `.env.example` and add your Gemini API key:
   ```bash
   cp DIIAI-19/.env.example DIIAI-19/.env
   ```
   Edit `DIIAI-19/.env`:
   ```env
   GEMINI_API_KEY=your_actual_gemini_api_key
   ```

## Usage

Run with the default sample prompt:
```bash
python DIIAI-19/assistant_agent.py
```

Or pass a custom prompt via `--prompt`:
```bash
python DIIAI-19/assistant_agent.py --prompt "What is cosine similarity in one paragraph?"
```

## Security

- `.env` is ignored via `.gitignore` so API keys are never committed to version control.
- `.env.example` provides a template without real credentials.
