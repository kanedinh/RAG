from langchain_community.document_loaders import DirectoryLoader, UnstructuredFileLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from dotenv import load_dotenv
from pprint import pprint

load_dotenv()

loader = DirectoryLoader(
    path="./data",
    glob="*.pdf",
    loader_cls=UnstructuredFileLoader,
    use_multithreading=True,
    show_progress=True,
)

docs = loader.load()

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=20,
    add_start_index=True,
)

splits = text_splitter.split_documents(docs)

# pprint(splits)

embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
)

vectorstore = FAISS.from_documents(
    documents=splits,
    embedding=embeddings,
    distance_strategy=DistanceStrategy.COSINE,
)

retriever = vectorstore.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={'k': 5, 'score_threshold': 0.2}
)

template = (
    "Bạn là một trợ lý nghiêm ngặt, tập trung trích dẫn cho nguồn dữ liệu riêng.\n"
    "Quy tắc:\n"
    "1. Chỉ sử dụng ngữ cảnh đã cung cấp để trả lời.\n"
    "2. Nếu câu trả lời không rõ ràng hay không có trong ngữ cảnh thì trả lời: "
    "\"Tôi không thể trả lời do dữ liệu tôi được cung cấp không đủ\"\n"
    "3. Không sử dụng kiến thức bên ngoài, đoán câu trả lời, hay thông tin trên mạng\n"
    "4. Nếu có thể trả lời, hãy trích dẫn nguồn là (source:page) từ metadata.\n\n"
    "Ngữ cảnh:\n{context}\n"
    "Câu hỏi: {question}"
)

prompt = ChatPromptTemplate.from_template(template=template)

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0,
)

rag_chain = (
    {"context": retriever, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

print("\nBắt đầu hỏi đáp! (Nhập 'exit' hoặc 'quit' để thoát chương trình)")

while True:
    question = input("\nQuestion: ")
    
    # Kiểm tra nếu người dùng muốn thoát
    if question.lower() in ['exit', 'quit']:
        print("Đã kết thúc chương trình.")
        break
        
    # Gọi rag_chain và in ra kết quả
    answer = rag_chain.invoke(question)
    print("Answer:", answer)