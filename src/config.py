"""Central configuration: environment settings, Unity Catalog layout,
market data series, issuer universe, and alert thresholds."""

from __future__ import annotations

from enum import StrEnum
from functools import lru_cache
from typing import Final, Literal

from pydantic import BaseModel, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Layer(StrEnum):
    BRONZE = "bronze"
    SILVER = "silver"
    GOLD = "gold"


class Settings(BaseSettings):
    """Loaded from .env / environment variables (names are case-insensitive)."""

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    # Databricks (from .env locally, from environment variables on Render)
    databricks_host: str
    databricks_token: SecretStr
    databricks_warehouse_id: str

    # External data sources, needed only by the ingestion scripts
    fred_api_key: SecretStr | None = None
    sec_user_agent: str | None = Field(
        default=None,
        description="SEC EDGAR requires a 'Name email' identifying the requester",
    )

    # If set, POST /review requires this code (header X-Access-Code). Leave unset locally.
    access_code: SecretStr | None = None

    # MLflow experiment for traces; None means /Users/<current user>/credit-surveillance-agent
    credit_experiment: str | None = None

    # Unity Catalog layout: workspace.credit_bronze / credit_silver / credit_gold
    catalog: str = "workspace"
    schema_prefix: str = "credit"

    def schema_name(self, layer: Layer) -> str:
        return f"{self.catalog}.{self.schema_prefix}_{layer.value}"

    def table_name(self, layer: Layer, table: str) -> str:
        return f"{self.schema_name(layer)}.{table}"


# Rating segments, matching the FRED spread buckets:
# IG = A or better, BBB, BB, HY = single-B, CCC = CCC and below
RatingBucket = Literal["IG", "BBB", "BB", "HY", "CCC"]


class SpreadSeries(BaseModel, frozen=True):
    series_id: str
    label: str
    bucket: RatingBucket


class Issuer(BaseModel, frozen=True):
    ticker: str
    name: str
    sector: str
    rating_bucket: RatingBucket  # approximate composite rating; verify and maintain
    legacy_ciks: tuple[str, ...] = ()  # older CIKs holding this issuer's history


def _default_widening_bps() -> dict[RatingBucket, float]:
    # Scaled to each bucket's typical spread level and volatility
    return {"IG": 25.0, "BBB": 35.0, "BB": 75.0, "HY": 100.0, "CCC": 200.0}


class AlertThresholds(BaseModel, frozen=True):
    widening_bps: dict[RatingBucket, float] = Field(default_factory=_default_widening_bps)
    zscore: float = 2.0  # ...or a move this many standard deviations above normal...
    lookback_days: int = 20  # ...over this many observations


# ICE BofA option-adjusted spread indices (percent) and Treasury yields on FRED.
# Note: FRED only carries a rolling ~3-year history for the ICE BofA series.
SPREAD_SERIES: Final[tuple[SpreadSeries, ...]] = (
    SpreadSeries(series_id="BAMLC0A0CM", label="US Corporate IG OAS", bucket="IG"),
    SpreadSeries(series_id="BAMLC0A4CBBB", label="US BBB OAS", bucket="BBB"),
    SpreadSeries(series_id="BAMLH0A0HYM2", label="US High Yield OAS", bucket="HY"),
    SpreadSeries(series_id="BAMLH0A1HYBB", label="US BB OAS", bucket="BB"),
    SpreadSeries(series_id="BAMLH0A3HYC", label="US CCC & Lower OAS", bucket="CCC"),
)

TREASURY_SERIES: Final[tuple[str, ...]] = ("DGS2", "DGS5", "DGS10", "T10Y2Y")

# MVP universe: mix of strong IG, BBB, and crossover names across sectors.
# CIKs are resolved at ingestion from SEC's ticker map, not hard-coded;
# legacy_ciks covers reorganizations where history sits under an old CIK.
# rating_bucket values are approximate composites: VERIFY against a current source.
ISSUERS: Final[tuple[Issuer, ...]] = (
    Issuer(ticker="JPM", name="JPMorgan Chase & Co.", sector="Financials", rating_bucket="IG"),
    Issuer(ticker="BAC", name="Bank of America Corp.", sector="Financials", rating_bucket="IG"),
    Issuer(ticker="GS", name="Goldman Sachs Group Inc.", sector="Financials", rating_bucket="BBB"),
    Issuer(ticker="WFC", name="Wells Fargo & Co.", sector="Financials", rating_bucket="BBB"),
    Issuer(ticker="T", name="AT&T Inc.", sector="Telecom & Media", rating_bucket="BBB"),
    Issuer(ticker="VZ", name="Verizon Communications Inc.", sector="Telecom & Media", rating_bucket="BBB"),
    Issuer(ticker="CMCSA", name="Comcast Corp.", sector="Telecom & Media", rating_bucket="IG"),
    Issuer(ticker="NFLX", name="Netflix Inc.", sector="Telecom & Media", rating_bucket="IG"),
    Issuer(
        ticker="XOM",
        name="Exxon Mobil Corp.",
        sector="Energy",
        rating_bucket="IG",
        legacy_ciks=("0000034088",),  # pre-July 2026 Texas redomiciliation
    ),
    Issuer(ticker="OXY", name="Occidental Petroleum Corp.", sector="Energy", rating_bucket="BBB"),
    Issuer(ticker="AAPL", name="Apple Inc.", sector="Technology", rating_bucket="IG"),
    Issuer(ticker="MSFT", name="Microsoft Corp.", sector="Technology", rating_bucket="IG"),
    Issuer(ticker="ORCL", name="Oracle Corp.", sector="Technology", rating_bucket="BBB"),
    Issuer(ticker="INTC", name="Intel Corp.", sector="Technology", rating_bucket="BBB"),
    Issuer(ticker="WMT", name="Walmart Inc.", sector="Consumer", rating_bucket="IG"),
    Issuer(ticker="M", name="Macy's Inc.", sector="Consumer", rating_bucket="BB"),
    Issuer(ticker="KHC", name="Kraft Heinz Co.", sector="Consumer", rating_bucket="BBB"),
    Issuer(ticker="PFE", name="Pfizer Inc.", sector="Healthcare", rating_bucket="IG"),
    Issuer(ticker="CVS", name="CVS Health Corp.", sector="Healthcare", rating_bucket="BBB"),
    Issuer(ticker="BA", name="Boeing Co.", sector="Industrials", rating_bucket="BBB"),
    Issuer(ticker="F", name="Ford Motor Co.", sector="Autos", rating_bucket="BBB"),
    Issuer(ticker="GM", name="General Motors Co.", sector="Autos", rating_bucket="BBB"),
    Issuer(ticker="DAL", name="Delta Air Lines Inc.", sector="Transportation", rating_bucket="BBB"),
    Issuer(ticker="CCL", name="Carnival Corp.", sector="Transportation", rating_bucket="BB"),
)

ALERTS: Final[AlertThresholds] = AlertThresholds()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]  # values come from env
