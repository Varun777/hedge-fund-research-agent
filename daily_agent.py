import os
import json
import time
import smtplib
import requests
import feedparser
import yfinance as yf

from datetime import datetime, timedelta, timezone
from email.mime.text import MIMEText
from rapidfuzz import fuzz, process
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

NEWS_FEEDS = [
    "https://www.prnewswire.com/rss/news-releases-list.rss",
    "https://www.globenewswire.com/RssFeed/subjectcode/1-News",
    "https://feeds.content.dowjones.io/public/rss/mw_topstories",
    "https://finance.yahoo.com/news/rssindex",
]

NASDAQ_LISTED_URL = "https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt"
OTHER_LISTED_URL = "https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt"
SEC_COMPANY_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"

HIGH_SIGNAL_KEYWORDS = [
    "earnings", "guidance", "upgrade", "downgrade", "acquisition",
    "merger", "buyout", "lawsuit", "partnership", "surge", "plunge",
    "beats", "misses", "raises", "cuts", "forecast", "outlook",
    "tariff", "layoffs", "restructuring", "contract", "market share",
    "deliveries", "sales", "reported", "results", "form 4", "insider"
]

SEC_USER_AGENT = os.getenv(
    "SEC_USER_AGENT",
    "Varun Hariharan varunhariharan2010@gmail.com"
)


def normalize_name(name):
    if not name:
        return ""

    name = name.lower()
    remove_words = [
        "inc.", "inc", "corporation", "corp.", "corp", "company", "co.",
        "co", "plc", "ltd.", "ltd", "limited", "class a", "class b",
        "common stock", "ordinary shares", "american depositary shares",
        "adr", "holdings", "holding", "group", "the"
    ]

    for word in remove_words:
        name = name.replace(word, "")

    return " ".join(name.replace(",", " ").replace(".", " ").split())


def get_news():
    articles = []

    for feed_url in NEWS_FEEDS:
        try:
            feed = feedparser.parse(feed_url)
            for entry in feed.entries[:25]:
                articles.append({
                    "title": entry.get("title", ""),
                    "summary": entry.get("summary", ""),
                    "link": entry.get("link", "")
                })
        except Exception as e:
            print(f"Feed failed: {feed_url} - {e}")

    return articles


def score_article(article):
    text = (article["title"] + " " + article["summary"]).lower()

    scoring_rules = {
        "earnings": 6,
        "reported": 5,
        "results": 5,
        "beats": 5,
        "misses": 5,
        "guidance": 5,
        "raises": 4,
        "cuts": 4,
        "upgrade": 3,
        "downgrade": 3,
        "acquisition": 4,
        "merger": 4,
        "buyout": 4,
        "surge": 3,
        "plunge": 3,
        "shares jumped": 3,
        "shares fell": 3,
        "lawsuit": 2,
        "restructuring": 2,
        "contract": 2,
        "market share": 2,
        "deliveries": 2,
        "sales": 1,
        "ai": 1,
        "form 4": 4,
        "insider": 4,
    }

    return sum(points for keyword, points in scoring_rules.items() if keyword in text)


def classify_earnings_timing(article):
    text = (article["title"] + " " + article["summary"]).lower()

    if any(word in text for word in [
        "reported", "reports", "posted", "beat", "beats",
        "missed", "misses", "results", "q1", "q2", "q3", "q4"
    ]):
        return "Earnings-linked / reported-results setup"

    if any(word in text for word in [
        "ahead of earnings", "before earnings", "expected to report",
        "will report", "earnings call"
    ]):
        return "Pre-earnings setup"

    if "earnings" in text:
        return "Earnings-linked; timing needs verification"

    return "Not clearly earnings-driven"


def filter_high_signal_news(articles):
    filtered = []
    seen_titles = set()

    for article in articles:
        title_key = article["title"].strip().lower()
        text = (article["title"] + " " + article["summary"]).lower()

        if title_key in seen_titles:
            continue

        if any(keyword in text for keyword in HIGH_SIGNAL_KEYWORDS):
            article["signal_score"] = score_article(article)
            article["earnings_timing"] = classify_earnings_timing(article)
            filtered.append(article)
            seen_titles.add(title_key)

    return sorted(filtered, key=lambda x: x["signal_score"], reverse=True)[:20]


def load_security_master():
    securities = []

    nasdaq_text = requests.get(NASDAQ_LISTED_URL, timeout=20).text
    other_text = requests.get(OTHER_LISTED_URL, timeout=20).text

    for line in nasdaq_text.splitlines()[1:]:
        parts = line.split("|")
        if len(parts) < 7 or "File Creation Time" in line:
            continue

        symbol, name, test_issue, etf = parts[0], parts[1], parts[3], parts[6]

        if test_issue == "Y" or etf == "Y":
            continue

        securities.append({
            "symbol": symbol,
            "name": name,
            "normalized_name": normalize_name(name)
        })

    for line in other_text.splitlines()[1:]:
        parts = line.split("|")
        if len(parts) < 7 or "File Creation Time" in line:
            continue

        symbol, name, etf, test_issue = parts[0], parts[1], parts[4], parts[6]

        if test_issue == "Y" or etf == "Y":
            continue

        securities.append({
            "symbol": symbol,
            "name": name,
            "normalized_name": normalize_name(name)
        })

    return securities


def load_sec_ticker_map():
    headers = {"User-Agent": SEC_USER_AGENT}
    data = requests.get(SEC_COMPANY_TICKERS_URL, headers=headers, timeout=20).json()

    ticker_map = {}

    for _, item in data.items():
        ticker = item["ticker"].upper()
        cik = str(item["cik_str"]).zfill(10)
        title = item["title"]

        ticker_map[ticker] = {
            "cik": cik,
            "title": title
        }

    return ticker_map


def extract_companies_with_llm(news):
    prompt = f"""
Extract public companies explicitly mentioned in the following news.

Return ONLY valid JSON. No markdown. No commentary.

Rules:
- Only companies explicitly mentioned.
- Do not guess.
- Include signal score and earnings timing from article if available.
- Do not say something is not earnings-related if earnings/results/call/reported/Q1/Q2/Q3/Q4 are mentioned.

Format:
[
  {{
    "company_name": "Snowflake",
    "signal_score": 8,
    "earnings_timing": "Earnings-linked / reported-results setup"
  }}
]

News:
{news}
"""

    response = client.responses.create(
        model="gpt-4.1-mini",
        input=prompt
    )

    try:
        return json.loads(response.output_text.strip())
    except Exception:
        print("Failed to parse company extraction")
        print(response.output_text)
        return []


def resolve_company_with_security_master(company_name, securities):
    normalized_query = normalize_name(company_name)

    if not normalized_query:
        return None

    choices = {
        security["normalized_name"]: security
        for security in securities
        if security["normalized_name"]
    }

    match = process.extractOne(
        normalized_query,
        choices.keys(),
        scorer=fuzz.token_set_ratio
    )

    if not match:
        return None

    matched_name, score, _ = match
    security = choices[matched_name]

    if score < 82:
        print(f"Rejected low-confidence match: {company_name} -> {security['name']} ({score})")
        return None

    return {
        "ticker": security["symbol"],
        "company_name": security["name"],
        "match_score": score
    }


def validate_ticker(ticker):
    try:
        stock = yf.Ticker(ticker)
        info = stock.info
        return info.get("marketCap") is not None
    except Exception:
        return False


def get_market_reaction(history):
    if history.empty or len(history) < 21:
        return {}

    closes = history["Close"]
    last_close = closes.iloc[-1]

    return {
        "one_day_return_percent": round(((last_close - closes.iloc[-2]) / closes.iloc[-2]) * 100, 2),
        "five_day_return_percent": round(((last_close - closes.iloc[-6]) / closes.iloc[-6]) * 100, 2),
        "twenty_day_return_percent": round(((last_close - closes.iloc[-21]) / closes.iloc[-21]) * 100, 2),
    }


def classify_entry_type(reaction):
    one_day = reaction.get("one_day_return_percent", 0)
    five_day = reaction.get("five_day_return_percent", 0)
    twenty_day = reaction.get("twenty_day_return_percent", 0)

    if twenty_day > 10:
        return "Momentum continuation"
    if five_day < -3 and twenty_day > 5:
        return "Pullback entry"
    if twenty_day < -10:
        return "Mean reversion or falling knife"
    if abs(one_day) > 5:
        return "Post-news reaction"
    return "Neutral"


def get_recent_insider_activity(ticker, sec_map, days_back=14):
    if ticker not in sec_map:
        return None

    cik = sec_map[ticker]["cik"]
    headers = {"User-Agent": SEC_USER_AGENT}
    url = f"https://data.sec.gov/submissions/CIK{cik}.json"

    try:
        data = requests.get(url, headers=headers, timeout=20).json()
        recent = data.get("filings", {}).get("recent", {})

        forms = recent.get("form", [])
        filing_dates = recent.get("filingDate", [])
        accession_numbers = recent.get("accessionNumber", [])

        cutoff = datetime.now(timezone.utc).date() - timedelta(days=days_back)

        form4_count = 0
        latest_dates = []

        for form, filing_date, accession in zip(forms, filing_dates, accession_numbers):
            if form != "4":
                continue

            try:
                parsed_date = datetime.strptime(filing_date, "%Y-%m-%d").date()
            except Exception:
                continue

            if parsed_date >= cutoff:
                form4_count += 1
                latest_dates.append(filing_date)

        if form4_count == 0:
            return {
                "form4_count_last_14_days": 0,
                "insider_signal": "No recent Form 4 activity detected"
            }

        return {
            "form4_count_last_14_days": form4_count,
            "latest_form4_dates": sorted(list(set(latest_dates)), reverse=True)[:5],
            "insider_signal": "Recent Form 4 activity detected; requires manual review for buy vs sell"
        }

    except Exception as e:
        print(f"SEC insider lookup failed for {ticker}: {e}")
        return {
            "form4_count_last_14_days": None,
            "insider_signal": "SEC lookup failed"
        }


def compute_dynamic_signal_score(base_score, market_data):
    score = base_score or 0

    market_cap = market_data.get("market_cap") or 0
    avg_volume = market_data.get("average_volume") or 0
    one_day = abs(market_data.get("one_day_return_percent") or 0)
    form4_count = market_data.get("form4_count_last_14_days") or 0

    if market_cap > 1_000_000_000_000:
        score += 4
    elif market_cap > 100_000_000_000:
        score += 3
    elif market_cap > 10_000_000_000:
        score += 2

    if avg_volume > 20_000_000:
        score += 3
    elif avg_volume > 5_000_000:
        score += 2
    elif avg_volume > 1_000_000:
        score += 1

    if one_day > 5:
        score += 3
    elif one_day > 2:
        score += 1

    if form4_count >= 3:
        score += 3
    elif form4_count >= 1:
        score += 1

    return score


def get_market_data_for_ticker(ticker, signal_score, earnings_timing, sec_map):
    try:
        stock = yf.Ticker(ticker)
        info = stock.info
        history = stock.history(period="6mo")
        reaction = get_market_reaction(history)
        insider = get_recent_insider_activity(ticker, sec_map)

        market_data = {
            "ticker": ticker,
            "company_name": info.get("longName"),
            "market_cap": info.get("marketCap"),
            "average_volume": info.get("averageVolume"),
            "current_price": info.get("currentPrice") or info.get("regularMarketPrice") or info.get("previousClose"),
            "forward_pe": info.get("forwardPE"),
            "trailing_pe": info.get("trailingPE"),
            "revenue_growth": info.get("revenueGrowth"),
            "profit_margins": info.get("profitMargins"),
            "operating_margins": info.get("operatingMargins"),
            "earnings_timing": earnings_timing,
            "signal_score": signal_score,
            "entry_type": classify_entry_type(reaction),
            **reaction,
            **(insider or {})
        }

        market_data["dynamic_signal_score"] = compute_dynamic_signal_score(signal_score, market_data)

        return market_data

    except Exception as e:
        print(f"Error loading {ticker}: {e}")
        return None


def build_prompt(context):
    return f"""
You are a hedge fund investment committee.

Write a SHORT, crisp morning memo.

Hard length limits:
- Executive Summary: max 5 bullets.
- Maximum 3 ideas.
- Each idea max 8 bullets.
- No long paragraphs.
- No fluff.
- No repeated boilerplate.

This is NOT financial advice.

Use only facts from provided data.

Never invent:
- historical tendencies
- analyst sentiment
- management quality
- price targets
- probabilities

Earnings rule:
- If earnings/results/call/reported/Q1/Q2/Q3/Q4 are mentioned, label as earnings-linked.
- Do NOT say "not earnings-related" unless there is no earnings signal in news or data.
- If unsure, say "earnings linkage needs verification."

Insider rule:
- Form 4 activity is only a signal.
- Do not assume buy or sell unless transaction detail is available.
- Say "requires manual review" when direction is unknown.

Every claim must be labeled:
- Market data fact
- News-derived fact
- Inference
- Hypothesis

Prioritize:
1. Insider Form 4 activity
2. Earnings-linked reactions
3. Major price reaction
4. Liquidity/tradability
5. Dynamic signal score

Context:
{context}

Format exactly:

# Daily Investment Memo

## TL;DR
- 3 to 5 bullets only.

## Top Ideas

### 1. TICKER — Company
- Setup:
- Signal:
- Market reaction:
- Insider activity:
- Why it matters:
- Watch level / invalidation:
- Next diligence:
- Verdict:

Repeat for max 3 ideas.

## Skip / Watchlist
- Keep this section under 5 bullets.
"""


def send_email(report):
    print("Preparing to send email...")

    sender = os.getenv("EMAIL_FROM")
    recipients_raw = os.getenv("EMAIL_TO")
    password = os.getenv("EMAIL_PASSWORD")

    print(f"EMAIL_FROM set: {sender is not None}")
    print(f"EMAIL_TO set: {recipients_raw is not None}")
    print(f"EMAIL_PASSWORD set: {password is not None}")

    if not sender or not recipients_raw or not password:
        print("Missing email environment variables")
        return

    recipients = [
        email.strip()
        for email in recipients_raw.split(",")
        if email.strip()
    ]

    subject = f"Daily Investment Memo - {datetime.now().strftime('%Y-%m-%d')}"

    message = MIMEText(report, "plain")
    message["Subject"] = subject
    message["From"] = sender
    message["To"] = ", ".join(recipients)

    try:
        print("Connecting to Gmail SMTP...")
        with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=30) as server:
            print("Logging into Gmail SMTP...")
            server.login(sender, password)

            print(f"Sending email to {recipients}...")
            server.sendmail(sender, recipients, message.as_string())

        print("Email sent successfully")

    except Exception as e:
        print(f"Email send failed: {type(e).__name__}: {e}")
        raise


def generate_report():
    print("Fetching news...")
    raw_news = get_news()

    print("Filtering news...")
    news = filter_high_signal_news(raw_news)

    print("Loading security master...")
    securities = load_security_master()

    print("Loading SEC ticker map...")
    sec_map = load_sec_ticker_map()

    print("Extracting companies...")
    companies = extract_companies_with_llm(news)

    resolved = []
    seen_tickers = set()

    for company in companies:
        result = resolve_company_with_security_master(
            company["company_name"],
            securities
        )

        if not result:
            continue

        ticker = result["ticker"]

        if ticker in seen_tickers:
            continue

        if validate_ticker(ticker):
            resolved.append({
                "ticker": ticker,
                "signal_score": company.get("signal_score", 0),
                "earnings_timing": company.get("earnings_timing", "Unknown")
            })

            seen_tickers.add(ticker)

    print("Fetching market + insider data...")
    market_data = []

    for item in resolved[:12]:
        data = get_market_data_for_ticker(
            ticker=item["ticker"],
            signal_score=item["signal_score"],
            earnings_timing=item["earnings_timing"],
            sec_map=sec_map
        )

        if data:
            market_data.append(data)

        time.sleep(0.1)

    market_data = sorted(
        market_data,
        key=lambda x: x["dynamic_signal_score"],
        reverse=True
    )

    context = {
        "market_data": market_data[:8]
    }

    print("Generating memo...")
    prompt = build_prompt(context)

    response = client.responses.create(
        model="gpt-4.1-mini",
        input=prompt
    )

    report = response.output_text

    try:
        output_path = "/tmp/daily_memo.md" if os.getenv("WEBSITE_SITE_NAME") else "daily_memo.md"

        with open(output_path, "w") as file:
            file.write(report)

        print(f"Memo saved to {output_path}")

    except Exception as e:
        print(f"Could not save memo file: {type(e).__name__}: {e}")

    print("\n===== DAILY MEMO =====\n")
    print(report)

    send_email(report)


if __name__ == "__main__":
    generate_report()