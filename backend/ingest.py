# PDF ingestion and chunking
import os
import fitz
from pathlib import Path
from typing import List, Dict
from pprint import pprint
import re

def _clean_text(text):
    """
    Làm sạch text trích từ PDF pháp lý:
    - Xóa chữ ký số cuối trang (Ký bởi: Cổng Thông tin...)
    - Bỏ header/footer lặp lại (CÔNG BÁO/Số...)
    - Chuẩn hóa khoảng trắng thừa
    """
    text = re.sub(
        r'Ký bởi:.*?(?:\+07:00|UTC)',
        '', text, flags=re.DOTALL
    )
    # Xóa dòng header CÔNG BÁO
    text = re.sub(r'CÔNG BÁO/Số.*?\n', '', text)
    # Xóa số trang đứng một mình (dòng chỉ có số)
    text = re.sub(r'^\s*\d+\s*$', '', text, flags=re.MULTILINE)
    # Chuẩn hóa nhiều dòng trống liên tiếp → 1 dòng trống
    text = re.sub(r'\n{3,}', '\n\n', text)
    # Chuẩn hóa khoảng trắng đầu dòng
    text = re.sub(r'[ \t]+', ' ', text)
    return text.strip()

def _split_by_dieu(text):
    pattern = r'(?=(?:^|\n)Điều\s+\d+\.)'
    parts = re.split(pattern, text, flags=re.MULTILINE)
    return [p.strip() for p in parts if p.strip()]

def extract_text_from_pdf(pdf_path):
    # Trích xuất text từ PDF, giữ metadata trang
    doc = fitz.open(pdf_path)
    pages = []
    for page_num, page in enumerate(doc):
        raw = page.get_text('text')
        text = _clean_text(raw)
        if text:
            pages.append({
                'text': text,
                'page_num': page_num,
                'source': Path(pdf_path).name
            })
    doc.close()
    return pages

# Chunking
def chunk_text(pages, chunk_size=600, overlap=100):
    """
    ---------------------------
    Chiến lược 2 lớp:
      1. Tách theo Điều khoản (ưu tiên — giữ ngữ nghĩa pháp lý)
      2. Nếu một Điều quá dài → tách tiếp theo từ với overlap

    chunk_size=600 từ: đủ chứa 1-2 điều luật thông thường.
    overlap=100 từ: đảm bảo context không bị mất ở ranh giới.

    ------- CLAUDE -------------
    """
    chunks = []

    for page_data in pages:
        text = page_data['text']
        # Lấy các điều khoản trong text
        dieu_parts = _split_by_dieu(text)

        if len(dieu_parts) < 2:
            dieu_parts = [text]

        for part in dieu_parts:
            words = part.split()
            if len(words) <= chunk_size:
                # Điều ngắn → giữ nguyên 1 chunk
                chunks.append({
                    **page_data,
                    'text': part,
                    'chunk_id': f'{page_data['source']}_p{page_data['page_num']}_c{len(chunks)}',
                    'word_count': len(words),
                })
            else:
                start = 0
                while start < len(words):
                    end = min(start + chunk_size, len(words))
                    chunk_words = words[start:end]
                    chunks.append({
                        **page_data,
                        'text': ' '.join(chunk_words),
                        'chunk_id': f"{page_data['source']}_p{page_data['page_num']}_c{len(chunks)}",
                        'word_count': len(chunk_words),
                    })
                    start += chunk_size - overlap

    return chunks

if __name__ == '__main__':
    pdf_path = '../vietnamese_legals/4. LUAT HON NHAN VA GIA DINH 2014.pdf'

    print("=== EXTRACT ===")
    pages = extract_text_from_pdf(pdf_path)
    print(f"Tổng số trang có nội dung: {len(pages)}")
    print("\n--- Trang 1 (đã làm sạch) ---")
    pprint(pages[0])

    print("\n=== CHUNK ===")
    chunks = chunk_text(pages)
    print(f"Tổng số chunks: {len(chunks)}")
    print(f"Word count trung bình: {sum(c['word_count'] for c in chunks) // len(chunks)}")
    print("\n--- 3 chunks đầu ---")
    for c in chunks[:3]:
        print(f"\n[{c['chunk_id']}] trang {c['page_num']} | {c['word_count']} từ")
        print(c['text'][:], "...")