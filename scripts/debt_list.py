import httpx
from src.config import get_settings

ua = {"User-Agent": get_settings().sec_user_agent}
targets = {
    "AAPL": "0000320193", "BA": "0000012927", "DAL": "0000027904", "GM": "0001467858",
    "M": "0000794367", "OXY": "0000797468", "WMT": "0000104169", "CCL": "0000815097",
    "INTC": "0000050863", "MSFT": "0000789019", "ORCL": "0001341439", "VZ": "0000732712",
    "PFE": "0000078003", "XOM": "0000034088",
}
KEYWORDS = ("Depreciation", "Amortization", "BeforeIncomeTaxes", "OperatingIncome")

for name, cik in targets.items():
    gaap = httpx.get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json",
                     headers=ua).json()["facts"]["us-gaap"]
    print(f"\n{name}:")
    for tag, body in gaap.items():
        if ("Interest" in tag and "Expense" in tag) or any(k in tag for k in KEYWORDS):
            usd = body.get("units", {}).get("USD", [])
            latest = max((e["filed"] for e in usd), default="")
            if latest >= "2025-06-01":
                print(f"  {tag}  (last filed {latest})")