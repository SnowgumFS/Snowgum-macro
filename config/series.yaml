# Every series is selected by LABEL TERMS, never by guessed codes.
# The first run resolves each spec against the live ABS/RBA catalogues, then pins the
# resolved identity in config/pinned.json. If a pinned series later changes identity
# or goes missing, the build fails instead of publishing.
# Run `python -m pipeline.build --discover` first; it lists candidates so terms can be tightened.
abs:
  unemployment_rate:
    dataflow_id: LF            # confirmed in the first discover run: LF = "Labour Force"
    dataflow_name: "Labour Force"
    # key: "..."               # optional SDMX key to shrink the download once dimensions are known
    match: ["Unemployment rate", "Persons", "Seasonally Adjusted", "Australia"]
    exclude: ["Trend", "Original"]
    freq: M
    max_age_days: 50
    bounds: [0, 25]
  gdp_qoq:
    # The name below matched no ABS dataflow. Set dataflow_id after the next discover run lists candidates.
    dataflow_name: "TO BE SET AFTER DISCOVERY"
    search: ["national accounts", "gross domestic", "national income", "GDP", "expenditure"]
    match: ["Gross domestic product", "Chain volume measures", "Seasonally Adjusted", "Percentage changes"]
    exclude: ["Trend", "Original", "per capita"]
    freq: Q
    max_age_days: 130
    bounds: [-12, 12]
  trimmed_mean_annual:
    # Three CPI dataflows exist (CPI, CPI_M monthly indicator, CPI_Q quarterly). Discover scans all three.
    # Set dataflow_id to whichever one carries the series once confirmed.
    dataflow_name: "TO BE SET AFTER DISCOVERY"
    scan: ["CPI_M", "CPI_Q", "CPI"]
    match: ["Trimmed mean", "Percentage change from corresponding period of previous year", "Australia"]
    exclude: []
    freq: M
    max_age_days: 50
    bounds: [-2, 15]
rba:
  cash_rate_target:
    url: "https://www.rba.gov.au/statistics/tables/csv/f1.1-data.csv"
    series_id: "FIRMMCRT"
    title_contains: "Cash Rate Target"
    max_age_days: 45
    bounds: [0, 20]
