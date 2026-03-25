import os
from typing import Dict, Optional, List
from enum import Enum
from pydantic import BaseModel, Field, SecretStr, field_validator, conint
from dotenv import load_dotenv

load_dotenv()

class ProviderConfig(BaseModel):
    """Configuration for a single LLM provider."""
    api_key: SecretStr = Field(..., description="API key for the LLM provider")
    base_url: Optional[str] = Field(None, description="Base URL for the provider's API")
    timeout: conint(gt=0) = Field(30, description="Request timeout in seconds")
    rate_limit: int = Field(60, description="Rate limit for the provider")
    max_tokens: int = Field(4096, description="Maximum number of tokens for the provider")

    @field_validator("api_key")
    def validate_api_key(cls, v):
        """Validate that the API key is not empty."""
        if not v.get_secret_value().strip():
            raise ValueError("API key cannot be empty")
        return v

    def get_masked_key(self) -> str:
        """Return a masked version of the API key for display."""
        key = self.api_key.get_secret_value()
        if len(key) > 8:
            return f"{key[:4]}...{key[-4:]}"
        return "[KEY TOO SHORT]"

class LLMProvider(Enum):
    """Supported LLM providers."""
    OPENAI = "openai"
    GEMINI = "gemini"
    GROQ = "groq"

class ProductionConfigManager:
    """Hospital-grade configuration manager with Pydantic validation."""

    def __init__(self, env_file: Optional[str] = ".env"):
        """Initialize by loading and validating all provider configurations."""
        # Load environment variables from specified file
        load_dotenv(env_file)
        self.provider_configs: Dict[LLMProvider, ProviderConfig] = {}

        # Environment variable mapping with defaults
        self.env_map = {
            LLMProvider.OPENAI: {
                "api_key": os.getenv("OPENAI_API_KEY"),
                "base_url": os.getenv("OPENAI_BASE_URL"),
                "timeout": self._safe_int_env("OPENAI_TIMEOUT", 30),
                "rate_limit": self._safe_int_env("OPENAI_RATE_LIMIT", 60),
                "max_tokens": self._safe_int_env("OPENAI_MAX_TOKENS", 4096)
            },
            LLMProvider.GEMINI: {
                "api_key": os.getenv("GEMINI_API_KEY"),
                "timeout": self._safe_int_env("GEMINI_TIMEOUT", 30),
                "rate_limit": self._safe_int_env("GEMINI_RATE_LIMIT", 60),
                "max_tokens": self._safe_int_env("GEMINI_MAX_TOKENS", 8192)
            },
            LLMProvider.GROQ: {
                "api_key": os.getenv("GROQ_API_KEY"),
                "timeout": self._safe_int_env("GROQ_TIMEOUT", 30),
                "rate_limit": self._safe_int_env("GROQ_RATE_LIMIT", 60),
                "max_tokens": self._safe_int_env("GROQ_MAX_TOKENS", 4096)
            }
        }

        # Load and validate each provider's config
        for provider, config_data in self.env_map.items():
            self._load_provider_config(provider, config_data)

        # Cross-provider validation (healthcare-specific rules)
        self._validate_cross_provider_rules()

        print(" ProductionConfigManager initialized successfully")

    def _safe_int_env(self, env_var: str, default: int) -> int:
        """Safely convert environment variable to int; return default on error."""
        value = os.getenv(env_var)
        if value is None:
            return default
        try:
            return int(value)
        except ValueError:
            print(f"  Warning: {env_var} is not a valid integer. Using default {default}.")
            return default

    def _load_provider_config(self, provider: LLMProvider, config_data: dict):
        """Attempt to create and store a ProviderConfig if API key exists."""
        # If no API key, skip this provider (optional but logged)
        if not config_data["api_key"]:
            print(f"  {provider.name} API key not found. Skipping configuration.")
            return

        try:
            # Create ProviderConfig instance; Pydantic validates fields
            config = ProviderConfig(**config_data)
            self.provider_configs[provider] = config
            print(f" Loaded {provider.name} (key: {config.get_masked_key()})")
        except Exception as e:
            print(f" Failed to load {provider.name}: {e}")

    def _validate_cross_provider_rules(self):
        """
        Enforce healthcare-specific rules across all configured providers.
        Raises ValueError if any rule is violated.
        """
        # Rule 1: At least one provider must be configured
        if not self.provider_configs:
            raise ValueError("No LLM providers configured. At least one is required for healthcare operation.")

        # Rule 2: For emergency response, all timeouts must be ≤ 30 seconds
        for provider, config in self.provider_configs.items():
            if config.timeout > 30:
                raise ValueError(
                    f"{provider.name} timeout ({config.timeout}s) exceeds the 30s maximum for healthcare."
                )

        # Rule 3: If both OpenAI and Gemini are configured, rate limits should not both be too low
        if LLMProvider.OPENAI in self.provider_configs and LLMProvider.GEMINI in self.provider_configs:
            openai_rate = self.provider_configs[LLMProvider.OPENAI].rate_limit
            gemini_rate = self.provider_configs[LLMProvider.GEMINI].rate_limit
            if openai_rate < 10 and gemini_rate < 10:
                raise ValueError("Both OpenAI and Gemini have very low rate limits (<10). Consider increasing them.")

        # You can add more rules as needed (e.g., max_tokens for large guideline retrieval)

    def get_config(self, provider: LLMProvider) -> ProviderConfig:
        """Return the validated configuration for a given provider."""
        if provider not in self.provider_configs:
            raise ValueError(f"{provider.name} is not configured. Check your .env file.")
        return self.provider_configs[provider]

    def get_fallback_chain(self) -> List[LLMProvider]:
        """
        Return a list of available providers in fallback order: OpenAI → Gemini → Groq.
        This ensures high availability.
        """
        order = [LLMProvider.OPENAI, LLMProvider.GEMINI, LLMProvider.GROQ]
        return [p for p in order if p in self.provider_configs]

    def validate_for_healthcare(self) -> bool:
        """
        Comprehensive validation for healthcare compliance.
        Returns True if all checks pass, otherwise raises ValueError.
        """
        self._validate_cross_provider_rules()  # already raises on failure
        # Additional healthcare checks can go here
        # For example: ensure max_tokens is sufficient for long medical texts
        for provider, config in self.provider_configs.items():
            if config.max_tokens < 2000:
                raise ValueError(f"{provider.name} max_tokens ({config.max_tokens}) is too low for medical guidelines.")
        return True

    def is_provider_available(self, provider: LLMProvider) -> bool:
        """Quick check if a provider is configured."""
        return provider in self.provider_configs


# ============= TEST THE COMPLETED MANAGER =============
def test_production_config():
    """Test the production configuration manager."""
    print("\n" + "="*60)
    print("HEALTHCARE CONFIGURATION VALIDATION")
    print("="*60)

    try:
        manager = ProductionConfigManager()
    except ValueError as e:
        print(f" Initialization failed: {e}")
        return

    print("\n1. Testing individual provider access:")
    for provider in LLMProvider:
        try:
            config = manager.get_config(provider)
            print(f"    {provider.name}: Timeout={config.timeout}s, "
                  f"RateLimit={config.rate_limit}/min, "
                  f"MaxTokens={config.max_tokens}")
            print(f"      Key: {config.get_masked_key()}")
        except ValueError as e:
            print(f"    {provider.name}: {e}")

    print("\n2. Fallback chain (for emergency failover):")
    fallback_chain = manager.get_fallback_chain()
    if fallback_chain:
        for i, provider in enumerate(fallback_chain):
            print(f"   {i+1}. {provider.name}")
    else:
        print("     No providers available!")

    print("\n3. Healthcare compliance check:")
    try:
        if manager.validate_for_healthcare():
            print("    PASS: Meets hospital response time and safety standards")
    except ValueError as e:
        print(f"   ❌ FAIL: {e}")

if __name__ == "__main__":
    test_production_config()    

