from langchain_core.tools import tool

# 답변 근거 FAQ (한국어) + 다국어 검색 키워드 / FAQ ภาษาเกาหลี + คีย์เวิร์ดหลายภาษา
FAQ = {
    "운영 시간": {
        "answer": "평일 09:00-18:00 (주말·공휴일 휴무)",
        "keywords": ["운영", "영업", "몇 시", "hours", "open", "business time",
                     "เวลาทำการ", "เปิดกี่โมง", "เปิดวัน", "ปิดกี่โมง"],
    },
    "환불": {
        "answer": "구매 후 7일 이내 환불 가능",
        "keywords": ["환불", "반품", "refund", "return", "money back",
                     "คืนเงิน", "คืนสินค้า", "ขอเงินคืน"],
    },
    "배송": {
        "answer": "결제 후 2~3일 이내 도착",
        "keywords": ["배송", "택배", "도착", "delivery", "shipping", "ship", "arrive",
                     "จัดส่ง", "ส่งของ", "พัสดุ", "ได้รับของ"],
    },
}


@tool
def search_faq(query: str) -> str:
    """Search the store FAQ (hours, refund, delivery). The query may be in any language
    (Korean, English, Thai). Returns the matching FAQ entries in Korean."""
    q = query.lower()
    hits = [f"{name}: {item['answer']}" for name, item in FAQ.items()
            if any(k.lower() in q for k in item["keywords"])]
    return "\n".join(hits) if hits else "관련 FAQ 없음"
