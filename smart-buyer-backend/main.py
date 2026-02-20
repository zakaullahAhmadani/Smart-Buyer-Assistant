from fastapi import FastAPI
from pydantic import BaseModel
import requests
from bs4 import BeautifulSoup
from transformers import pipeline

app = FastAPI()

# Load sentiment model (lightweight)
sentiment_model = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english"
)

class ProductRequest(BaseModel):
    url: str
    budget: float


def scrape_product(url):
    try:
        headers = {
            "User-Agent": "Mozilla/5.0"
        }

        response = requests.get(url, headers=headers)
        soup = BeautifulSoup(response.text, "html.parser")

        # These selectors are generic (may need adjustment per website)
        title = soup.title.string if soup.title else "Unknown Product"

        price_tag = soup.find("span")
        price = 0
        if price_tag:
            try:
                price = float(''.join(filter(str.isdigit, price_tag.text)))
            except:
                price = 0

        reviews = []
        review_tags = soup.find_all("p")
        for r in review_tags[:5]:
            reviews.append(r.text)

        return title, price, reviews

    except Exception as e:
        return "Error", 0, []


def analyze_reviews(reviews):
    positive = 0
    for review in reviews:
        result = sentiment_model(review)[0]
        if result["label"] == "POSITIVE":
            positive += 1

    total = len(reviews)
    positive_percent = (positive / total) * 100 if total else 0
    return positive_percent


@app.post("/analyze")
def analyze_product(data: ProductRequest):

    title, price, reviews = scrape_product(data.url)

    positive_percent = analyze_reviews(reviews)

    budget_status = "Within Budget ✅" if price <= data.budget else "Over Budget ❌"

    score = positive_percent if price <= data.budget else positive_percent - 20
    verdict = "Recommended ✅" if score > 60 else "Not Recommended ❌"

    return {
        "title": title,
        "price": price,
        "positive_reviews_percent": positive_percent,
        "budget_status": budget_status,
        "verdict": verdict
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)