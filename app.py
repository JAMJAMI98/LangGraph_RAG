import os
from dotenv import load_dotenv
import streamlit as st
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.chains import ConversationalRetrievalChain
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from tempfile import NamedTemporaryFile
from langchain.prompts import PromptTemplate

from typing import TypedDict, List
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langgraph.graph import StateGraph, END, START

# 환경변수 로드
load_dotenv()
openai_api_key = os.getenv("OPENAI_API_KEY")

# Streamlit 페이지 설정
st.set_page_config(page_title="LangGraph + RAG 챗봇", layout="wide")
st.title("📄 LangGraph 구조와 RAG를 이용한 화장품 마케팅 챗봇 구성")

# PDF 업로드
uploaded_file = st.file_uploader("PDF 파일을 업로드하세요", type=["pdf"])

if uploaded_file:
    with NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(uploaded_file.read())
        tmp_path = tmp_file.name

    # PDF 문서 로딩
    loader = PyPDFLoader(tmp_path)
    pages = loader.load()

    # [TODO] 청크 사이즈와 오버랩을 바꿔가며 RAG 챗봇의 성능 변화를 확인해 보세요.
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    docs = splitter.split_documents(pages)

    # 벡터 저장소
    embeddings = OpenAIEmbeddings(api_key=openai_api_key, model="text-embedding-3-small")
    vectorstore = FAISS.from_documents(docs, embeddings)

    # Retriever 구성
    retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 5})

    # LLM 및 시스템 메시지 포함한 프롬프트 템플릿
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.2, api_key=openai_api_key)

    class ChatState(TypedDict):
        messages: List
        context: str  # RAG 문서 내용 저장
        product_type: str  # 선택한 상품 타입 저장
        retriever: None    # Retriever 저장
        chat_history: List

    # [TODO] 시스템 프롬프트를 바꿔가며 RAG 챗봇의 성능 변화를 확인해 보세요.
    system_prompt = SystemMessage(
        content="""
당신은 화장품 마케팅 전문가입니다.
        """
    )

    # 노드 정의
    ## 입력 노드
    def get_input(state: ChatState) -> ChatState:
        q = st.chat_input("어떤 상품을 찾으시나요?")
        if not q:
            st.stop()           # 입력 전까지 기다림
        st.chat_message("user").write(q)
        state["chat_history"].append(("user", q))
        state["messages"].append(HumanMessage(content=q))
        return state

    ## 검색 노드
    def retriever_node(state: ChatState) -> ChatState:
        query = state["messages"][-1].content
        product_type = state.get("product_type")

        with st.spinner(f"{product_type}을 검색합니다."):
            all_docs = state["retriever"].vectorstore.similarity_search(query)
            filtered_docs = [doc for doc in all_docs if doc.metadata.get("product_type") == product_type]

            context = "\n".join([doc.page_content for doc in filtered_docs])
        state["context"] = context
        return state

    ## RAG를 활용한 챗 노드
    def chat_node(state: ChatState) -> ChatState:
        question = state["messages"][-1].content
        context = state.get("context", "")  

    # [TODO] 답변의 포맷을 바꿔가며 RAG 챗봇의 응답을 조절해보세요.
        prompt = f"""다음은 사용자의 질문입니다:
{question}

다음은 참고할 수 있는 문서입니다:
{context}

이 정보를 바탕으로 상품의 이름을 답변하세요.
        """

        with st.spinner("답변을 생성중입니다."):
            llm_message = state["messages"] + [HumanMessage(content=prompt)]
            response = llm.invoke(llm_message)
        state["messages"].append(response)
        state["chat_history"].append(("assistant", response.content))

        return state

    ## 종료 확인 노드
    def check_quit(state: ChatState) -> str:
        last_msg = state["messages"][-1].content.lower()
        if any(x in last_msg for x in ["quit", "exit", "그만", "종료"]):
            return "end"
        return "continue"

    # --- A) 세션 초기화 ---
    if "state" not in st.session_state:
        st.session_state.state = {
            "messages":[system_prompt],
            "context":"",
            "product_type":"",
            "retriever":retriever,
            "chat_history": []
        }
        st.session_state.retriever = retriever
        st.session_state.next_node = START

    # --- B) 현재 노드별 UI & 스텝 실행 ---
    # streamlit에서는 LangGraph로 설정 시, 모든 노드를 한 번에 실행하는 문제점이 있습니다.
    # 사용자와의 실시간 상호작용을 가능하게 하기 위해,
    # 각각의 엣지를 직접 설정해주는 과정을 거칩니다.
    @st.fragment
    def run_graph():
        node = st.session_state.next_node

        # 1) 이전 메시지 출력
        for role, content in st.session_state.state["chat_history"]:
            st.chat_message(role).write(content)

        # 2) 사용자 질문 입력
        if node == START or node == "get_input":
            new_state = get_input(st.session_state.state)
            check_next = check_quit(new_state)
            if check_next == "end":
                next_node = "quit"
            else:
                next_node = "retriever"

        # 3) RAG 검색
        elif node == "retriever":
            new_state = retriever_node(st.session_state.state)
            next_node = "chat"

        # 4) LLM 응답
        elif node == "chat":
            new_state = chat_node(st.session_state.state)
            last = new_state["messages"][-1]
            st.chat_message("assistant").write(last.content)
            next_node = "get_input"

        # 5) 종료
        elif node == "quit":
            st.chat_message("assistant").write("챗봇을 종료합니다! 😊")
            next_node = END
            st.stop()

        # 안전장치
        else:
            new_state = st.session_state.state
            next_node = "get_input"

        # --- C) 세션 업데이트 ---
        st.session_state.state = new_state
        st.session_state.next_node = next_node
        st.rerun(scope='fragment')

    run_graph()
else:
    st.info("먼저 PDF 파일을 업로드하세요.")
