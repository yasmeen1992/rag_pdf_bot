import os
from dotenv import load_dotenv
from huggingface_hub import InferenceClient

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import PromptTemplate

load_dotenv()

# 1) تحميل الـ Vector Store
store = FAISS.load_local(
    "store",
    HuggingFaceEmbeddings(model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"),
    allow_dangerous_deserialization=True
)

# 2) تهيئة نموذج Hugging Face باستخدام InferenceClient
client = InferenceClient(
    model="google/gemma-2-2b-it",
    token=os.getenv("HF_TOKEN")
)

# 3) القالب (Prompt Template)
template = """انت مساعد ذكي تجيب إجابات دقيقة من النص التالي فقط.
لو السؤال مش موجود في النص رد "المعلومة غير متوفرة في المستند".

السياق:
{context}

السؤال:
{question}

الإجابة:"""

prompt = PromptTemplate(
    input_variables=["context", "question"],
    template=template
)

# 4) دالة الإجابة
def answer_question(question):
    docs = store.similarity_search(question, k=3)
    context = "\n\n".join([d.page_content for d in docs])

    final_prompt = prompt.format(context=context, question=question)

    try:
        # استخدام text_generation من Hugging Face
        response = client.chat_completion(
            messages=[{
                    "role": "system",
                    "content": "أجب فقط من النص المتاح ولا تخترع معلومات."
                },
                {"role": "user", "content": final_prompt}],
            max_tokens=512,
            temperature=0.1,
        )
        answer = response.choices[0].message["content"]
        return answer
    except Exception as e:
        return f"حدث خطأ: {str(e)}"


# تشغيل الشات
if __name__ == "__main__":
    print("🤖 جاهز لاستقبال الأسئلة. اكتب 'خروج' للإغلاق.\n")

    while True:
        user_q = input("سؤال: ")

        if user_q == "خروج":
            break

        answer = answer_question(user_q)
        print("\nرد الذكاء الاصطناعي:")
        print(answer)
        print("-" * 50 + "\n")
