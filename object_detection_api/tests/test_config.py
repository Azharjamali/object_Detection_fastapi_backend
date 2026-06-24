"""Unit tests for configuration."""

from app.core.config import Settings, get_settings


class TestSettings:
    """Tests for application settings."""

    def test_default_model_name(self) -> None:
        """Default model should be yolov8n."""
        settings = Settings(_env_file=None)
        assert settings.model_name == "yolov8n"

    def test_device_returns_cpu_when_gpu_disabled(self) -> None:
        """GPU disabled should force CPU device."""
        settings = Settings(_env_file=None, enable_gpu=False)
        assert settings.device == "cpu"

    def test_confidence_threshold_bounds(self) -> None:
        """Confidence threshold should accept valid range."""
        settings = Settings(_env_file=None, confidence_threshold=0.75)
        assert settings.confidence_threshold == 0.75

    def test_parse_allowed_origins_from_string(self) -> None:
        """Comma-separated origins should be parsed to list."""
        settings = Settings(_env_file=None, allowed_origins="http://a.com,http://b.com")
        assert "http://a.com" in settings.allowed_origins
        assert "http://b.com" in settings.allowed_origins

    def test_get_settings_cached(self) -> None:
        """get_settings should return the same cached instance."""
        get_settings.cache_clear()
        s1 = get_settings()
        s2 = get_settings()
        assert s1 is s2
