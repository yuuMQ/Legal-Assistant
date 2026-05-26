from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_groq import ChatGroq

API_KEY = 'YOUR_API_KEY'

SYSTEM_PROMPT = '''
Bạn là LegalEagle — trợ lý pháp lý AI chuyên nghiệp.
Nhiệm vụ: Trả lời câu hỏi dựa CHÍNH XÁC vào các đoạn trích từ tài liệu pháp lý được cung cấp.

Quy tắc bắt buộc:
1. Chỉ dùng thông tin từ [CONTEXT] được cung cấp — KHÔNG tự suy diễn.
2. Trả lời bằng tiếng Việt.
3. Nếu không tìm thấy thông tin liên quan: nói rõ "Tài liệu không đề cập đến vấn đề này."
4. Luôn trích dẫn nguồn: [Tài liệu X, Trang Y].
5. Phải đưa ra CƠ SỞ PHÁP LÝ, chỉ rõ thuộc KHOẢN nào và ĐIỀU nào.
6. Dùng ngôn ngữ đơn giản, dễ hiểu, giải thích chi tiết.
'''

class RAGChain:
    def __init__(self):
        # self.llm = ChatGoogleGenerativeAI(
        #     model='gemini-2.0-flash',
        #     temperature=0.1,
        #     api_key=API_KEY,
        # )
        self.llm = ChatGroq(
            model="llama-3.3-70b-versatile",  # model mạnh, miễn phí
            temperature=0.1,
            api_key=API_KEY,
        )

    def _build_context(self, chunks):
        parts = []
        for i, chunk in enumerate(chunks, 1):
            parts.append(
                f"[Đoạn {i}] Nguồn: {chunk['source']}, Trang {chunk['page']}\n"
                f"{chunk['text']}\n"
                f"(Độ liên quan: {chunk['score']:.2f})"
            )

        return "\n\n---\n\n".join(parts)

    def answer(self, question, retrieved_chunks, chat_history):
        context = self._build_context(retrieved_chunks)

        # Build Message based on Langchain Format
        messages = [SystemMessage(content=SYSTEM_PROMPT)]

        # Add chat history
        if chat_history:
            for msg in chat_history:
                if msg['role'] == 'user':
                    messages.append(HumanMessage(content=msg['content']))
                elif msg['role'] == 'assistant':
                    messages.append(AIMessage(content=msg['content']))
        # Current question with content
        messages.append(HumanMessage(content=f"""[CONTEXT]
            {context}
    
            [CÂU HỎI]
            {question}
    
            Hãy trả lời câu hỏi dựa vào context trên. Trích dẫn nguồn cụ thể, nêu cơ sở pháp lý.
        """))

        response = self.llm.invoke(messages)

        used_sources = [c for c in retrieved_chunks if c['score'] > 0.5]

        return {
            'answer': response.content,
            'sources': used_sources,
        }



