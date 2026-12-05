"""Simple assistant agent built with AgentScope 2.0.12 and Google Gemini."""

import argparse
import asyncio
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from agentscope.agent import Agent, ReActConfig
from agentscope.credential import GeminiCredential
from agentscope.formatter import GeminiChatFormatter
from agentscope.message import Msg, UserMsg
from agentscope.model import GeminiChatModel
from agentscope.state import AgentState


DEFAULT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_PROMPT = (
    "Explain in 3 concise bullet points how AI agents combine an LLM, "
    "memory, and tools to solve user tasks."
)
SYSTEM_PROMPT = (
    "You are a helpful, concise AI assistant. Answer clearly and accurately, "
    "and organize technical explanations into easy-to-read points."
)


def load_api_key() -> str:
    """Load and validate GEMINI_API_KEY from .env or the environment."""
    env_path = Path(__file__).resolve().parent / ".env"
    if env_path.exists():
        load_dotenv(dotenv_path=env_path)
    else:
        load_dotenv()

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "your_gemini_api_key_here":
        print(
            "Error: GEMINI_API_KEY is not set.\n"
            "Please configure your API key before running this script:\n"
            f"  1. Copy {Path(__file__).resolve().parent / '.env.example'} to "
            f"{env_path}\n"
            "  2. Set GEMINI_API_KEY=<your_actual_api_key> in that .env file\n"
            "     (or export GEMINI_API_KEY in your shell environment).",
            file=sys.stderr,
        )
        sys.exit(1)

    return api_key


def build_agent(api_key: str, model_name: str) -> Agent:
    """Create and configure an AgentScope assistant agent backed by Gemini."""
    credential = GeminiCredential(api_key=api_key)
    formatter = GeminiChatFormatter()
    model = GeminiChatModel(
        credential=credential,
        model=model_name,
        formatter=formatter,
        stream=False,
    )
    memory_state = AgentState()

    return Agent(
        name="Assistant",
        system_prompt=SYSTEM_PROMPT,
        model=model,
        state=memory_state,
        react_config=ReActConfig(max_iters=5),
    )


async def run_agent(prompt: str, api_key: str, model_name: str) -> Msg:
    """Send a user message to the assistant agent and return its reply."""
    agent = build_agent(api_key=api_key, model_name=model_name)
    user_message = UserMsg(name="User", content=prompt)
    return await agent.reply(user_message)


def parse_args() -> argparse.Namespace:
    """Parse optional CLI arguments for prompt and model override."""
    parser = argparse.ArgumentParser(
        description="Run a simple AgentScope assistant agent with Gemini.",
    )
    parser.add_argument(
        "-p",
        "--prompt",
        type=str,
        default=DEFAULT_PROMPT,
        help="Prompt to send to the assistant agent.",
    )
    parser.add_argument(
        "-m",
        "--model",
        type=str,
        default=os.getenv("GEMINI_MODEL", DEFAULT_MODEL),
        help=f"Gemini model ID to use (default: {DEFAULT_MODEL}).",
    )
    return parser.parse_args()


def main() -> None:
    """Entry point for loading credentials, running the agent, and handling errors."""
    api_key = load_api_key()
    args = parse_args()

    print(f"Model: {args.model}")
    print(f"User:  {args.prompt}\n")

    try:
        reply_msg = asyncio.run(
            run_agent(prompt=args.prompt, api_key=api_key, model_name=args.model),
        )
    except Exception as exc:  # noqa: BLE001 - provide friendly CLI error output
        err_text = str(exc)
        err_lower = err_text.lower()
        if "not allowed by policy" in err_lower or any(
            token in err_lower
            for token in ("connect", "timeout", "network", "dns", "ssl")
        ):
            print(
                f"Network Error: Could not reach the Gemini API.\n"
                f"Check your internet connection or proxy settings.\n"
                f"Details: {err_text}",
                file=sys.stderr,
            )
        elif any(
            token in err_lower
            for token in ("api key", "api_key", "unauthenticated", "401", "403", "permission")
        ):
            print(
                f"Authentication Error: Failed to authenticate with Gemini API.\n"
                f"Verify that GEMINI_API_KEY in your .env file is valid and active.\n"
                f"Details: {err_text}",
                file=sys.stderr,
            )
        else:
            print(
                f"Agent Execution Error: {type(exc).__name__}: {err_text}",
                file=sys.stderr,
            )
        sys.exit(1)

    response_text = reply_msg.get_text_content()
    print("Assistant:")
    print(response_text if response_text else "(No text content returned.)")


if __name__ == "__main__":
    main()
