import re
from typing import Optional


def extract_budget_from_prompt(prompt: Optional[str]) -> Optional[int]:
    """
    Trích xuất ngân sách (VNĐ) từ câu prompt nếu có nhắc đến.
    Không tìm thấy -> trả về None.
    """
    if not prompt or not prompt.strip():
        return None

    text = prompt.lower().strip()

    # 1. Dạng "7 triệu", "6.5 triệu", "7tr", "5,5 tr"
    m_trieu = re.search(r"(\d+(?:[.,]\d+)?)\s*(?:triệu|tr)\b", text)
    if m_trieu:
        num = float(m_trieu.group(1).replace(",", "."))
        return int(round(num * 1_000_000))

    # 2. Dạng "500k", "1500 k"
    m_k = re.search(r"(\d+(?:[.,]\d+)?)\s*k\b", text)
    if m_k:
        num = float(m_k.group(1).replace(",", "."))
        return int(round(num * 1_000))

    # 3. Dạng số tiền lớn viết liền/phân cách (ví dụ: 7000000 hoặc 7.000.000)
    m_vnd = re.search(r"\b(\d{1,3}(?:[.,]\d{3})+|\d{5,})\s*(?:vnđ|vnd|đ)?\b", text)
    if m_vnd:
        raw_digits = re.sub(r"[.,]", "", m_vnd.group(1))
        if raw_digits.isdigit():
            return int(raw_digits)
    return None