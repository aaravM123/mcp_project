import asyncio
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

env_path = Path(__file__).parent.parent / ".env.local"
load_dotenv(env_path)

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.inference.callModels import (  # noqa: E402
    AnthropicCaller,
    GeminiCaller,
    OpenAICaller,
)


async def test_openai():
    print("\n" + "=" * 60)
    print("Testing OpenAI Caller...")
    print("=" * 60)

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("SKIPPED: OPENAI_API_KEY not set")
        print("  Set it in .env.local: OPENAI_API_KEY='your-key'")
        return None

    try:
        caller = OpenAICaller(model_name="gpt-3.5-turbo", api_key=api_key)
        response = await caller.call("Say 'Hello' in one word.")
        print(f"SUCCESS: {response[:100]}...")
        return True
    except Exception as e:
        print(f"FAILED: {type(e).__name__}: {e}")
        return False


async def test_anthropic():
    print("\n" + "=" * 60)
    print("Testing Anthropic Caller...")
    print("=" * 60)

    api_key = os.getenv("CLAUDE_API_KEY")
    if not api_key:
        print("SKIPPED: CLAUDE_API_KEY not set")
        print("  Set it in .env.local: CLAUDE_API_KEY='your-key'")
        return None

    try:
        caller = AnthropicCaller(model_name="claude-3-haiku-20240307", api_key=api_key)
        response = await caller.call("Say 'Hello' in one word.")
        print(f"SUCCESS: {response[:100]}...")
        return True
    except Exception as e:
        print(f"FAILED: {type(e).__name__}: {e}")
        return False


async def test_gemini():
    print("\n" + "=" * 60)
    print("Testing Gemini Caller...")
    print("=" * 60)

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("SKIPPED: GEMINI_API_KEY not set")
        print("  Set it in .env.local: GEMINI_API_KEY='your-key'")
        return None

    try:
        caller = GeminiCaller(model_name="gemini-2.0-flash-exp", api_key=api_key)
        response = await caller.call("Say 'Hello' in one word.")
        print(f"SUCCESS: {response[:100]}...")
        return True
    except Exception as e:
        print(f"FAILED: {type(e).__name__}: {e}")
        return False


async def run_all_tests():
    print("\n" + "=" * 60)
    print("MODEL CALLER TESTS")
    print("=" * 60)
    print("\nNote: Set environment variables in .env.local file:")
    print("  - OPENAI_API_KEY")
    print("  - CLAUDE_API_KEY")
    print("  - GEMINI_API_KEY")
    print("\nAdding 3-second delays between API calls to avoid rate limiting...")

    DELAY_BETWEEN_CALLS = 3.0

    results = []

    results.append(await test_openai())
    await asyncio.sleep(DELAY_BETWEEN_CALLS)

    results.append(await test_anthropic())
    await asyncio.sleep(DELAY_BETWEEN_CALLS)

    results.append(await test_gemini())

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    passed = sum(1 for r in results if r is True)
    failed = sum(1 for r in results if r is False)
    skipped = sum(1 for r in results if r is None)
    total = len(results)

    print(f"Passed: {passed}/{total}")
    if failed > 0:
        print(f"Failed: {failed}")
    if skipped > 0:
        print(f"Skipped: {skipped} (API keys not set)")

    if passed == total:
        print("\nAll tests passed!")
    elif failed == 0:
        print(f"\nAll configured tests passed! ({skipped} skipped)")
    else:
        print(f"\n{total - passed} test(s) skipped or failed")

    return failed == 0


if __name__ == "__main__":
    success = asyncio.run(run_all_tests())
    sys.exit(0 if success else 1)
