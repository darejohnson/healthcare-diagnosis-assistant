"""
MEDICAL LLM CLIENT
Goal: Build a production-grade client that:
- Uses ProductionConfigManager for settings
- Makes async calls to OpenAI (primary) and Gemini (fallback)
- Implements retry logic with exponential backoff
- Tracks token usage
"""

import asyncio
import logging
from typing import Any, Dict, Optional
from urllib import response

#import google.generativeai as genai
from aiohttp import client
from click import prompt
import google.genai as genai
import openai
from openai import AsyncOpenAI
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
    before_sleep_log,
)

from .config import LLMProvider, ProductionConfigManager

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TokenUsage:
    """Simple token usage tracker."""

    def __init__(self):
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0

    def add_usage(self, prompt: int, completion: int):
        self.prompt_tokens += prompt
        self.completion_tokens += completion
        self.total_tokens += prompt + completion

    def __str__(self):
        return f"Tokens: {self.total_tokens} (prompt: {self.prompt_tokens}, completion: {self.completion_tokens})"


class MedicalLLMClient:
    """Async LLM client with fallback, retries, and token tracking."""

    def __init__(self, config_manager: ProductionConfigManager):
        self.config_manager = config_manager
        self.usage = TokenUsage()
        # Lazy-initialized clients
        self._openai_client: Optional[AsyncOpenAI] = None
        self._gemini_client = None

    def _get_openai_client(self) -> AsyncOpenAI:
        """Lazy initialization of OpenAI async client."""
        if self._openai_client is None:
            config = self.config_manager.get_config(LLMProvider.OPENAI)
            # Use the correct attribute name (underscore)
            self._openai_client = AsyncOpenAI(
                api_key=config.api_key.get_secret_value(),
                timeout=config.timeout
            )
        return self._openai_client

    def _get_gemini_client(self):
        """Lazy initialization of Gemini client (sync)."""
        if self._gemini_client is None:
            config = self.config_manager.get_config(LLMProvider.GEMINI)
            # genai.configure(api_key=config.api_key.get_secret_value())
            # You can choose the model here, e.g., 'gemini-1.5-pro'
            self._gemini_client = genai.Client(api_key=config.api_key.get_secret_value())
        return self._gemini_client

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type((
            openai.APITimeoutError,
            openai.APIConnectionError,
            openai.RateLimitError,
        )),
        before_sleep=before_sleep_log(logger, logging.WARNING)
    )
    async def _call_openai(self, prompt: str, **kwargs) -> Dict[str, Any]:
        """Make async call to OpenAI with retry logic."""
        client = self._get_openai_client()
        config = self.config_manager.get_config(LLMProvider.OPENAI)

        response = await client.chat.completions.create(
            model="gpt-4",  # Or get from config if you add that field
            messages=[{"role": "user", "content": prompt}],
            max_tokens=config.max_tokens,
            temperature=kwargs.get("temperature", 0.7),
            **kwargs
        )

        # Update token usage
        self.usage.add_usage(
            prompt=response.usage.prompt_tokens,
            completion=response.usage.completion_tokens
        )

        # Return a dict with content and usage info
        return {
            "content": response.choices[0].message.content,
            "usage": {
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
            }
        }

    async def _call_gemini(self, prompt: str, **kwargs) -> Dict[str, Any]:
        """
        Make async call to Gemini by running the sync client in a thread pool.
        """
        client = self._get_gemini_client()
        config = self.config_manager.get_config(LLMProvider.GEMINI)

        # Run the sync generate_content in a thread to avoid blocking
        def sync_call():
            response = client.models.generate_content(
                model='gemini-2.0-flash',contents=prompt,
                config=genai.types.GenerateContentConfig(
                    max_output_tokens=kwargs.get("max_tokens", config.max_tokens),
                    temperature=kwargs.get("temperature", 0.7),
                )
            )
            prompt_tokens = len(prompt.split())
            completion_tokens = len(response.text.split())
            return {
                "content": response.text,
                "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                }
            }

        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(None, sync_call)

        # Update token usage
        self.usage.add_usage(
            prompt=result["usage"]["prompt_tokens"],
            completion=result["usage"]["completion_tokens"]
        )
        return result

    async def generate(self, prompt: str, provider: Optional[LLMProvider] = None) -> str:
        """
        Generate response using specified provider or fallback chain.
        Returns the generated text.
        """
        # Determine the order of providers to try
        if provider is None:
            chain = self.config_manager.get_fallback_chain()
            if not chain:
                raise RuntimeError("No providers available")
        else:
            chain = [provider]

        last_error = None
        for prov in chain:
            try:
                if prov == LLMProvider.OPENAI:
                    result = await self._call_openai(prompt)
                elif prov == LLMProvider.GEMINI:
                    result = await self._call_gemini(prompt)
                else:
                    continue  # Skip unsupported providers (like GROQ for now)

                logger.info(f"✅ {prov.name} call succeeded. {self.usage}")
                return result["content"]

            except Exception as e:
                logger.warning(f"❌ {prov.name} failed: {e}")
                last_error = e
                continue

        raise RuntimeError(f"All providers failed. Last error: {last_error}")

    async def generate_with_structured_output(self, prompt: str, json_schema: dict) -> dict:
        """
        (Stretch) Generate JSON that conforms to a schema.
        For OpenAI, you can use response_format={ "type": "json_object" }.
        """
        # Example using OpenAI's JSON mode
        client = self._get_openai_client()
        config = self.config_manager.get_config(LLMProvider.OPENAI)

        response = await client.chat.completions.create(
            model="gpt-4",
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
            max_tokens=config.max_tokens,
            temperature=0.2
        )
        # Parse JSON response (simple; you may want error handling)
        import json
        content = response.choices[0].message.content
        return json.loads(content)


# ============= TEST SKELETON =============
async def test_medical_llm_client():
    from config import ProductionConfigManager
    config = ProductionConfigManager()
    client = MedicalLLMClient(config)

    prompt = "What are the first-line treatments for hypertension in adults? Provide a concise answer."

    try:
        print("\nTesting OpenAI...")
        response = await client.generate(prompt, provider=LLMProvider.OPENAI)
        print(f"Response: {response[:200]}...")
    except Exception as e:
        print(f"OpenAI failed: {e}")

    try:
        print("\nTesting fallback (will try OpenAI then Gemini)...")
        response = await client.generate(prompt)  # no provider = fallback
        print(f"Response: {response[:200]}...")
    except Exception as e:
        print(f"Fallback failed: {e}")

    print(f"\nTotal usage so far: {client.usage}")


if __name__ == "__main__":
    asyncio.run(test_medical_llm_client())