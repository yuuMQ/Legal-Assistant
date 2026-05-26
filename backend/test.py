# backend/test_api.py
import requests
import json

BASE_URL = "http://localhost:8000"
PDF_PATH = r"F:\LegalAssistant\vietnamese_legals\4. LUAT HON NHAN VA GIA DINH 2014.pdf"


def test_upload():
    print("\n=== TEST UPLOAD ===")
    with open(PDF_PATH, "rb") as f:
        resp = requests.post(
            f"{BASE_URL}/upload",
            files={"file": ("4. LUAT HON NHAN VA GIA DINH 2014.pdf", f, "application/pdf")}
        )
    print(f"Status: {resp.status_code}")
    print(json.dumps(resp.json(), ensure_ascii=False, indent=2))


def test_list_documents():
    print("\n=== TEST LIST DOCUMENTS ===")
    resp = requests.get(f"{BASE_URL}/documents")
    print(f"Status: {resp.status_code}")
    print(json.dumps(resp.json(), ensure_ascii=False, indent=2))


def test_query(question: str, session_id: str = "test1"):
    print(f"\n=== TEST QUERY ===")
    print(f"Câu hỏi: {question}")
    resp = requests.post(
        f"{BASE_URL}/query",
        json={
            "question": question,
            "session_id": session_id,
            "top_k": 5
        }
    )
    print(f"Status: {resp.status_code}")
    data = resp.json()
    print(f"\nTrả lời:\n{data['answer']}")
    print(f"\nNguồn trích dẫn ({len(data['sources'])}):")
    for src in data["sources"]:
        print(f"  - {src['source']} | Trang {src['page']} | Score: {src['score']:.2f}")


def test_clear_session(session_id: str = "test1"):
    print("\n=== TEST CLEAR SESSION ===")
    resp = requests.delete(f"{BASE_URL}/session/{session_id}")
    print(f"Status: {resp.status_code}")
    print(json.dumps(resp.json(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    # Chạy từng bước — comment/uncomment tùy nhu cầu

    # Bước 1: Upload PDF (chỉ cần chạy 1 lần)
    test_upload()

    # Bước 2: Kiểm tra đã index chưa
    test_list_documents()

    # Bước 3: Hỏi đáp
    test_query("Điều kiện để kết hôn là gì?")
    test_query("Tuổi kết hôn tối thiểu là bao nhiêu?")
    test_query("Ly hôn cần những điều kiện gì?")

    # Bước 4: Hỏi follow-up cùng session (test multi-turn)
    test_query("Điều đó áp dụng cho người nước ngoài không?", session_id="test1")

    # Bước 5: Xóa session
    test_clear_session("test1")