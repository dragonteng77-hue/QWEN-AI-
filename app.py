import streamlit as st
import groq
import io
import pandas as pd
import edge_tts
import asyncio
import requests
import json
from pypdf import PdfReader
from docx import Document
from openpyxl import load_workbook

# ================= 頁面設定 =================
st.set_page_config(page_title="AI 教學助手 (Groq/Ollama)", page_icon="🤖", layout="wide")
st.title("🤖 AI 教學助手")
st.markdown("支援 Groq 雲端模型與 Ollama 本地開源模型。上傳文件讓 AI 閱讀，並支援台灣女聲朗讀。")

# ================= 文件解析函數 =================
def parse_pdf(file_bytes: bytes) -> str:
    try:
        pdf_file = PdfReader(io.BytesIO(file_bytes))
        text = ""
        for page in pdf_file.pages:
            text += page.extract_text() + "\n"
        return text.strip()
    except Exception as e:
        return f"PDF 解析錯誤: {str(e)}"


def parse_docx(file_bytes: bytes) -> str:
    try:
        doc = Document(io.BytesIO(file_bytes))
        text = "\n".join([para.text for para in doc.paragraphs])
        return text.strip()
    except Exception as e:
        return f"Word 解析錯誤: {str(e)}"


def parse_excel(file_bytes: bytes) -> str:
    try:
        df = pd.read_excel(io.BytesIO(file_bytes), sheet_name=None)
        text = ""
        for sheet_name, sheet_df in df.items():
            text += f"--- Sheet: {sheet_name} ---\n"
            text += sheet_df.to_csv(index=False) + "\n"
        return text.strip()
    except Exception as e:
        return f"Excel 解析錯誤: {str(e)}"


def parse_text(file_bytes: bytes) -> str:
    try:
        return file_bytes.decode('utf-8').strip()
    except:
        return file_bytes.decode('latin-1').strip()


def extract_file_content(uploaded_file) -> str:
    file_bytes = uploaded_file.getvalue()
    filename = uploaded_file.name.lower()
    if filename.endswith('.pdf'):
        return parse_pdf(file_bytes)
    elif filename.endswith('.docx'):
        return parse_docx(file_bytes)
    elif filename.endswith(('.xlsx', '.xls')):
        return parse_excel(file_bytes)
    elif filename.endswith('.txt'):
        return parse_text(file_bytes)
    else:
        return "不支援的檔案格式。目前支援: .pdf, .docx, .xlsx, .txt"


# ================= 語音合成函數 (Edge TTS) =================
async def text_to_speech(text: str, voice: str = "zh-TW-HsiaoChenNeural") -> bytes:
    """
    將文字轉換為 MP3 音訊 bytes
    預設使用台灣女聲 (HsiaoChen)
    """
    communicate = edge_tts.Communicate(text, voice)
    mp3_data = b""
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            mp3_data += chunk["data"]
    return mp3_data


def get_audio_button(message_index: int, text: str):
    """
    為每則 AI 訊息生成語音播放按鈕
    """
    button_key = f"play_audio_{message_index}"
    if st.button("🔊 朗讀", key=button_key):
        with st.spinner("正在生成語音..."):
            try:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                audio_bytes = loop.run_until_complete(text_to_speech(text))
                loop.close()
                if audio_bytes:
                    st.audio(audio_bytes, format="audio/mp3")
                else:
                    st.error("語音生成失敗，請稍後再試。")
            except Exception as e:
                st.error(f"語音生成錯誤: {str(e)}")


# ================= AI 模型呼叫函數 =================
def call_groq(api_key: str, model: str, messages: list) -> str:
    """呼叫 Groq API"""
    client = groq.Groq(api_key=api_key)
    response = client.chat.completions.create(
        model=model,
        messages=messages
    )
    return response.choices[0].message.content


def call_ollama(model: str, messages: list) -> str:
    """
    呼叫本地 Ollama API
    確保 Ollama 已安裝並啟動 (http://localhost:11434)
    ⚠️注意：Streamlit Cloud 雲端部署無法連接你本機的 ollama，雲端環境只能用Groq
    """
    url = "http://localhost:11434/api/chat"
    payload = {
        "model": model,
        "messages": messages,
        "stream": False
    }
    try:
        response = requests.post(url, json=payload, timeout=120)
        response.raise_for_status()
        data = response.json()
        return data["message"]["content"]
    except requests.exceptions.RequestException as e:
        return f"Ollama 呼叫錯誤：{str(e)}。\n提醒：Streamlit Cloud 雲端平台不能使用本機 Ollama，請切換 Groq。"


# ================= 頁面UI主邏輯 =================
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "file_context" not in st.session_state:
    st.session_state.file_context = ""

# 側邊欄設定
with st.sidebar:
    st.header("⚙️模型設定")
    mode = st.radio("選擇模式", ["Groq雲端", "Ollama本地"])
    if mode == "Groq雲端":
        groq_key = st.text_input("Groq API Key", type="password")
        groq_model = st.selectbox("Groq模型", ["llama3-8b-8192","llama3-70b-8192","mixtral-8x7b-32768"])
    else:
        ollama_model = st.text_input("Ollama模型名稱", value="llama3")

    st.divider()
    st.subheader("📂上傳檔案")
    uploaded_file = st.file_uploader("上傳 pdf / docx / xlsx / txt", type=["pdf","docx","xlsx","txt"])
    if uploaded_file:
        with st.spinner("讀取檔案..."):
            content = extract_file_content(uploaded_file)
            st.session_state.file_context = content
        st.success(f"已載入檔案：{uploaded_file.name}")
        with st.expander("預覽檔案內容"):
            st.text_area("內容", value=st.session_state.file_context, height=200)

    if st.button("🗑️清空對話紀錄"):
        st.session_state.chat_history.clear()
        st.rerun()


# 繪製歷史對話
for idx, chat in enumerate(st.session_state.chat_history):
    with st.chat_message(chat["role"]):
        st.markdown(chat["content"])
        if chat["role"] == "assistant":
            get_audio_button(message_index=idx, text=chat["content"])


# 使用者輸入
user_input = st.chat_input("輸入你的問題...")
if user_input:
    # 組合prompt，如果有檔案內容就塞進去
    full_prompt = user_input
    if st.session_state.file_context.strip():
        full_prompt = f"""以下是參考文件內容：
{st.session_state.file_context}

使用者問題：{user_input}
請依據上面文件內容回答，如果文件沒有相關資訊就如實告知。
"""
    st.session_state.chat_history.append({"role":"user", "content": full_prompt})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        resp_placeholder = st.empty()
        try:
            messages = []
            for item in st.session_state.chat_history:
                messages.append({"role":item["role"], "content":item["content"]})

            if mode == "Groq雲端":
                if not groq_key:
                    ai_reply = "請輸入Groq API Key！"
                else:
                    ai_reply = call_groq(groq_key, groq_model, messages)
            else:
                ai_reply = call_ollama(ollama_model, messages)

            resp_placeholder.markdown(ai_reply)
            st.session_state.chat_history.append({"role":"assistant", "content": ai_reply})

        except Exception as err:
            err_msg = f"發生錯誤：{str(err)}"
            resp_placeholder.error(err_msg)
            st.session_state.chat_history.append({"role":"assistant", "content": err_msg})
    st.rerun()
