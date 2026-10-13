from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="PLAYERPULSE_", env_file=".env", extra="ignore")

    database_url: str = "sqlite:///playerpulse.db"
    redis_url: str = ""  # empty -> process-local in-memory online store
    admin_token: str = "change-me"
    id_salt: str = "change-me-too"
    retention_days: int = 365
    psi_warn: float = 0.1
    psi_alert: float = 0.25
