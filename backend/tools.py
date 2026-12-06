from langchain_core.tools import tool

FAQ = {
    "운영 시간": "평일 09:00-18:00 (주말·공휴일 휴무)",
    "환불": "구매 후 7일 이내 환불 가능",
    "배송": "결제 후 2~3일 이내 도착",
}

@tool
def search_faq(query: str) -> str:
    """Search the FAQ for info related to the customer's question."""
    hits = [f"{k}: {v}" for k, v in FAQ.items() if k in query]
    return "\n".join(hits) if hits else "관련 FAQ 없음"