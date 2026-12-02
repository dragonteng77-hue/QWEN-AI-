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
from PIL import Image

# ================= 頁面設定 =================
st.set_page_config(page_title="AI 教學助手 (Groq/Ollama)", page_icon="🤖", layout="wide")
st.title("🤖 AI 教學助手")
st.markdown("支援 Groq 雲端模型與 Ollama 本地開源模型。上傳文件/圖片讓 AI 閱讀，並支援台灣女聲朗讀。")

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
        return ""

# ================= Groq API 驗證 + 取得模型清單 =================
@st.cache_data(ttl=300)
def groq_get_model_list(api_key: str):
    try:
        client = groq.Groq(api_key=api_key)
        model_list_raw = client.models.list()
        chat_models = []
        for m in model_list_raw.data:
            # 過濾對話類模型
            if m.active and any(k in m.id for k in ["instruct", "gpt-oss", "qwen", "llama"]):
                chat_models.append(m.id)
        return True, sorted(chat_models)
    except Exception as e:
        return False, str(e)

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
def call_groq_text(api_key: str, model: str, messages: list) -> str:
    """純文字Groq呼叫"""
    client = groq.Groq(api_key=api_key)
    response = client.chat.completions.create(
        model=model,
        messages=messages
    )
    return response.choices[0].message.content

def call_groq_image(api_key: str, model: str, prompt:str, image_b64:str) -> str:
    """圖片視覺識別"""
    client = groq.Groq(api_key=api_key)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{image_b64}"}
                }
            ]
        }
    ]
    response = client.chat.completions.create(model=model, messages=messages)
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
if "groq_model_options" not in st.session_state:
    st.session_state.groq_model_options = ["openai/gpt-oss-20b"]
if "groq_key_valid" not in st.session_state:
    st.session_state.groq_key_valid = False
if "upload_img_b64" not in st.session_state:
    st.session_state.upload_img_b64 = None

# 側邊欄設定
with st.sidebar:
    st.header("⚙️模型設定")
    mode = st.radio("選擇模式", ["Groq雲端", "Ollama本地"])

    if mode == "Groq雲端":
        groq_key = st.text_input("Groq API Key", type="password")
        # 【新增：驗證並載入模型清單按鈕】
        if st.button("✅ 驗證並載入模型清單"):
            if not groq_key:
                st.warning("請先輸入 Groq API Key！")
            else:
                with st.spinner("驗證金鑰、拉取模型清單..."):
                    ok, res = groq_get_model_list(groq_key)
                    if ok:
                        st.session_state.groq_model_options = res
                        st.session_state.groq_key_valid = True
                        st.success(f"✅ API Key 有效！共載入 {len(res)} 個對話模型")
                    else:
                        st.session_state.groq_key_valid = False
                        st.error(f"❌ 驗證失敗：{res}")
        groq_model = st.selectbox("Groq模型", st.session_state.groq_model_options)

    else:
        ollama_model = st.text_input("Ollama模型名稱", value="llama3")

    st.divider()
    st.subheader("📂上傳檔案 / 圖片")
    uploaded_file = st.file_uploader("上傳 pdf / docx / xlsx / txt / png / jpg", type=["pdf","docx","xlsx","txt","png","jpg","jpeg"])
    if uploaded_file:
        filename = uploaded_file.name.lower()
        # 判斷是圖片還是文件
        if filename.endswith(("png","jpg","jpeg")):
            import base64
            img_bytes = uploaded_file.getvalue()
            st.session_state.upload_img_b64 = base64.b64encode(img_bytes).decode()
            st.image(img_bytes, caption=uploaded_file.name, use_column_width=True)
            st.session_state.file_context = ""
            st.success(f"已載入圖片：{uploaded_file.name}，提問時AI會讀取這張圖")
        else:
            st.session_state.upload_img_b64 = None
            with st.spinner("讀取檔案..."):
                content = extract_file_content(uploaded_file)
                st.session_state.file_context = content
            st.success(f"已載入檔案：{uploaded_file.name}")
            with st.expander("預覽檔案內容"):
                st.text_area("內容", value=st.session_state.file_context, height=200)

    if st.button("🗑️清空對話紀錄 + 清除檔案圖片"):
        st.session_state.chat_history.clear()
        st.session_state.file_context = ""
        st.session_state.upload_img_b64 = None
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
    # 圖片優先
    if st.session_state.upload_img_b64 is not None:
        st.session_state.chat_history.append({"role":"user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)
        with st.chat_message("assistant"):
            resp_placeholder = st.empty()
            try:
                if mode == "Groq雲端":
                    if not groq_key or not st.session_state.groq_key_valid:
                        ai_reply = "⚠️請先輸入並驗證有效的 Groq API Key！"
                    else:
                        ai_reply = call_groq_image(groq_key, groq_model, user_input, st.session_state.upload_img_b64)
                else:
                    ai_reply = "⚠️Ollama模式目前不支援圖片辨識，請切換Groq雲端並選支援視覺的模型(llama-4-scout)！"
                resp_placeholder.markdown(ai_reply)
                st.session_state.chat_history.append({"role":"assistant", "content": ai_reply})
            except Exception as err:
                err_msg = f"發生錯誤：{str(err)}"
                resp_placeholder.error(err_msg)
                st.session_state.chat_history.append({"role":"assistant", "content": err_msg})
        st.rerun()

    else:
        # 純文字 + 文件內容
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
                    if not groq_key or not st.session_state.groq_key_valid:
                        ai_reply = "⚠️請先輸入並驗證有效的 Groq API Key！"
                    else:
                        ai_reply = call_groq_text(groq_key, groq_model, messages)
                else:
                    ai_reply = call_ollama(ollama_model, messages)

                resp_placeholder.markdown(ai_reply)
                st.session_state.chat_history.append({"role":"assistant", "content": ai_reply})

            except Exception as err:
                err_msg = f"發生錯誤：{str(err)}"
                resp_placeholder.error(err_msg)
                st.session_state.chat_history.append({"role":"assistant", "content": err_msg})
        st.rerun()
