import streamlit as st
import groq
import io
import base64
import pandas as pd
import edge_tts
import asyncio
import requests
from pypdf import PdfReader
from docx import Document
from openpyxl import load_workbook
from openai import OpenAI
import anthropic

# ====================== 常數定義 ======================
GROQ_VISION_MODELS = [
    "llama-3.2-11b-vision-preview",
    "llama-3.2-90b-vision-preview",
    "llama-4-scout-17b-16e-instruct"
]
OPENAI_VISION_MODELS = ["gpt-4o-mini","gpt-4o"]
ANTHROPIC_VISION_MODELS = ["claude-3-haiku-20240307","claude-3-sonnet-20240229","claude-3-opus-20240229"]

# ====================== 頁面設定 ======================
st.set_page_config(page_title="AI 教學助手 Groq/OpenAI/Claude/Ollama", page_icon="🤖", layout="wide")
st.title("🤖 AI 教學助手")
st.markdown("ChatGPT/Claude風格對話，支援PDF/Word/Excel/TXT/圖片上傳、台灣女聲朗讀；支援 Groq / OpenAI / Claude / Ollama")

# ====================== 文件解析函數 ======================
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

# ====================== Groq 取得文字模型清單 ======================
@st.cache_data(ttl=300)
def groq_fetch_text_models(api_key: str):
    try:
        client = groq.Groq(api_key=api_key)
        resp = client.models.list()
        all_models = [m.id for m in resp.data if m.active]
        text_models = [mid for mid in all_models if mid not in GROQ_VISION_MODELS]
        return True, text_models, ""
    except Exception as e:
        return False, [], str(e)

# ====================== Edge‑TTS 語音朗讀 ======================
async def text_to_speech(text: str, voice: str = "zh-TW-HsiaoChenNeural") -> bytes:
    communicate = edge_tts.Communicate(text, voice)
    mp3_data = b""
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            mp3_data += chunk["data"]
    return mp3_data

def render_audio_btn(msg_idx: int, content: str):
    btn_key = f"tts_{msg_idx}"
    if st.button("🔊朗讀", key=btn_key):
        with st.spinner("產生語音中..."):
            try:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                audio = loop.run_until_complete(text_to_speech(content))
                loop.close()
                if audio:
                    st.audio(audio, format="audio/mp3")
                else:
                    st.error("語音產生失敗")
            except Exception as e:
                st.error(f"語音錯誤：{str(e)}")

# ====================== AI呼叫函數 Groq ======================
def groq_text_call(api_key: str, model_id: str, messages: list):
    client = groq.Groq(api_key=api_key)
    res = client.chat.completions.create(model=model_id, messages=messages)
    return res.choices[0].message.content

def groq_vision_call(api_key: str, model_id: str, user_prompt: str, image_b64: str, file_context: str):
    client = groq.Groq(api_key=api_key)
    content_list = []
    if file_context.strip():
        content_list.append({"type":"text", "text":f"參考文件內容:\n{file_context}\n\n使用者問題:{user_prompt}"})
    else:
        content_list.append({"type":"text", "text": user_prompt})
    content_list.append({"type":"image_url", "image_url":{"url":f"data:image/png;base64,{image_b64}"}})
    msg = [{"role":"user", "content": content_list}]
    res = client.chat.completions.create(model=model_id, messages=msg)
    return res.choices[0].message.content

# ====================== AI呼叫函數 OpenAI ======================
def openai_text_call(api_key:str, model_id:str, messages:list):
    client = OpenAI(api_key=api_key)
    resp = client.chat.completions.create(model=model_id, messages=messages)
    return resp.choices[0].message.content

def openai_vision_call(api_key:str, model_id:str, prompt:str, image_b64:str, file_context:str):
    client = OpenAI(api_key=api_key)
    content = []
    if file_context.strip():
        content.append({"type":"text","text":f"參考文件內容:\n{file_context}\n\n使用者問題:{prompt}"})
    else:
        content.append({"type":"text","text":prompt})
    content.append({"type":"image_url","image_url":{"url":f"data:image/png;base64,{image_b64}"}})
    msg = [{"role":"user","content":content}]
    res = client.chat.completions.create(model=model_id, messages=msg)
    return res.choices[0].message.content

# ====================== AI呼叫函數 Claude(Anthropic) ======================
def claude_text_call(api_key:str, model_id:str, messages:list):
    client = anthropic.Anthropic(api_key=api_key)
    resp = client.messages.create(model=model_id, messages=messages, max_tokens=2048)
    return resp.content[0].text

def claude_vision_call(api_key:str, model_id:str, prompt:str, image_b64:str, file_context:str):
    client = anthropic.Anthropic(api_key=api_key)
    content = []
    if file_context.strip():
        content.append({"type":"text","text":f"參考文件內容:\n{file_context}\n\n使用者問題:{prompt}"})
    else:
        content.append({"type":"text","text":prompt})
    content.append({"type":"image","source":{"type":"base64","media_type":"image/png","data":image_b64}})
    resp = client.messages.create(model=model_id, messages=[{"role":"user","content":content}], max_tokens=2048)
    return resp.content[0].text

# ====================== Ollama ======================
def ollama_call(model: str, messages: list):
    url = "http://localhost:11434/api/chat"
    payload = {"model":model, "messages":messages, "stream":False}
    try:
        r = requests.post(url, json=payload, timeout=120)
        r.raise_for_status()
        data = r.json()
        return data["message"]["content"]
    except requests.exceptions.RequestException as e:
        return f"Ollama呼叫失敗：{str(e)}\n⚠️Streamlit Cloud無法連接本機Ollama，請切換雲端API"

# ====================== Session狀態初始化 ======================
def init_session():
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "file_context" not in st.session_state:
        st.session_state.file_context = ""
    if "image_b64" not in st.session_state:
        st.session_state.image_b64 = None
    if "groq_key_valid" not in st.session_state:
        st.session_state.groq_key_valid = False
    if "groq_text_models" not in st.session_state:
        st.session_state.groq_text_models = []

init_session()

# ====================== 側邊欄UI ======================
with st.sidebar:
    st.header("⚙️設定")
    provider = st.radio("API供應商", ["Groq雲端", "OpenAI", "Claude(Anthropic)", "Ollama本地"])

    selected_model = None
    model_category = "文字型(僅文件/純文字)"

    if provider == "Groq雲端":
        groq_apikey = st.text_input("Groq API Key", type="password")
        if st.button("✅驗證並載入文字模型"):
            if not groq_apikey.strip():
                st.warning("請輸入API Key")
            else:
                with st.spinner("驗證金鑰"):
                    ok, txt_mod, err_msg = groq_fetch_text_models(groq_apikey)
                    if ok:
                        st.session_state.groq_key_valid = True
                        st.session_state.groq_text_models = txt_mod
                        st.success(f"✅金鑰有效！文字模型:{len(txt_mod)}個｜視覺模型內建3支")
                    else:
                        st.session_state.groq_key_valid = False
                        st.error(f"❌驗證失敗：{err_msg}")
        model_category = st.radio("模型類別", ["文字型(僅文件/純文字)", "視覺型(可讀圖片+文件)"])
        if model_category == "文字型(僅文件/純文字)":
            if st.session_state.groq_text_models:
                selected_model = st.selectbox("選擇文字模型", st.session_state.groq_text_models)
            else:
                st.info("請先驗證API Key載入模型清單")
        else:
            st.info("💡Groq視覺模型為內建；呼叫失敗多半代表帳號尚未開通權限")
            selected_model = st.selectbox("選擇Groq視覺模型", GROQ_VISION_MODELS)

    elif provider == "OpenAI":
        openai_apikey = st.text_input("OpenAI API Key", type="password")
        model_category = st.radio("模型類別", ["視覺型(可讀圖片+文件)"])
        selected_model = st.selectbox("選擇OpenAI視覺模型", OPENAI_VISION_MODELS)

    elif provider == "Claude(Anthropic)":
        claude_apikey = st.text_input("Claude API Key", type="password")
        model_category = st.radio("模型類別", ["視覺型(可讀圖片+文件)"])
        selected_model = st.selectbox("選擇Claude視覺模型", ANTHROPIC_VISION_MODELS)

    elif provider == "Ollama本地":
        ollama_model_name = st.text_input("Ollama模型名稱", value="llama3")
        selected_model = ollama_model_name
        model_category = "文字型(僅文件/純文字)"

    st.divider()
    st.subheader("📂上傳資料")
    up_file = st.file_uploader("上傳PDF/docx/xlsx/txt / 圖片(png,jpg,jpeg)",
                               type=["pdf","docx","xlsx","txt","png","jpg","jpeg"])

    if up_file:
        fn = up_file.name.lower()
        if fn.endswith(("png","jpg","jpeg")):
            st.session_state.file_context = ""
            img_bytes = up_file.getvalue()
            st.session_state.image_b64 = base64.b64encode(img_bytes).decode()
            st.image(img_bytes, caption=up_file.name, use_column_width=True)
            st.success(f"已載入圖片 {up_file.name}")
        else:
            st.session_state.image_b64 = None
            with st.spinner("讀取文件..."):
                content = extract_file_content(up_file)
                st.session_state.file_context = content
            st.success(f"已載入文件 {up_file.name}")
            with st.expander("預覽文件內容"):
                st.text_area("內容", st.session_state.file_context, height=180)

    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("🗑全部清空"):
            st.session_state.chat_history.clear()
            st.session_state.file_context = ""
            st.session_state.image_b64 = None
            st.rerun()
    with col2:
        if st.button("🧹清除圖片"):
            st.session_state.image_b64 = None
            st.rerun()
    with col3:
        if st.button("🧹清除文件"):
            st.session_state.file_context = ""
            st.rerun()

# ====================== 繪製歷史對話 ======================
for idx, msg in enumerate(st.session_state.chat_history):
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            render_audio_btn(idx, msg["content"])

# ====================== 聊天輸入框 ======================
user_query = st.chat_input("輸入問題，按Enter送出...")
if user_query:
    block_send = False
    warn_msg = ""

    # 前置檢查
    if provider == "Groq雲端":
        if not st.session_state.groq_key_valid:
            block_send = True
            warn_msg = "⚠️尚未驗證有效的Groq API Key，請先至側邊欄驗證"
        if model_category == "文字型(僅文件/純文字)" and selected_model is None:
            block_send = True
            warn_msg = "⚠️請先選擇文字模型(先驗證API Key載入模型清單)"
        if st.session_state.image_b64 is not None and model_category == "文字型(僅文件/純文字)":
            block_send = True
            warn_msg = "⚠️目前已載入圖片，請切換【視覺型】模型類別，才能辨識圖片內容"
    elif provider == "OpenAI":
        if not openai_apikey:
            block_send = True
            warn_msg = "⚠️請輸入 OpenAI API Key"
    elif provider == "Claude(Anthropic)":
        if not claude_apikey:
            block_send = True
            warn_msg = "⚠️請輸入 Claude API Key"
    elif provider == "Ollama本地":
        if st.session_state.image_b64 is not None:
            block_send = True
            warn_msg = "⚠️Ollama模式不支援圖片辨識，請切換Groq/OpenAI/Claude，或清除圖片"

    if block_send:
        st.warning(warn_msg)
    else:
        st.session_state.chat_history.append({"role":"user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        with st.chat_message("assistant"):
            placeholder = st.empty()
            ai_answer = ""
            try:
                if provider == "Groq雲端":
                    if st.session_state.image_b64 is not None:
                        ai_answer = groq_vision_call(
                            api_key=groq_apikey,
                            model_id=selected_model,
                            user_prompt=user_query,
                            image_b64=st.session_state.image_b64,
                            file_context=st.session_state.file_context
                        )
                    else:
                        messages = []
                        for h in st.session_state.chat_history:
                            if h["role"] == "user" and st.session_state.file_context.strip() and len(messages)==0:
                                prompt_with_doc = f"""參考文件內容：
{st.session_state.file_context}

使用者問題：{h['content']}
依據文件回答，沒有資料就如實告知。"""
                                messages.append({"role":"user", "content": prompt_with_doc})
                            else:
                                messages.append({"role":h["role"], "content":h["content"]})
                        ai_answer = groq_text_call(groq_apikey, selected_model, messages)

                elif provider == "OpenAI":
                    if st.session_state.image_b64 is not None:
                        ai_answer = openai_vision_call(openai_apikey, selected_model, user_query, st.session_state.image_b64, st.session_state.file_context)
                    else:
                        messages = list(st.session_state.chat_history)
                        ai_answer = openai_text_call(openai_apikey, selected_model, messages)

                elif provider == "Claude(Anthropic)":
                    if st.session_state.image_b64 is not None:
                        ai_answer = claude_vision_call(claude_apikey, selected_model, user_query, st.session_state.image_b64, st.session_state.file_context)
                    else:
                        messages = list(st.session_state.chat_history)
                        ai_answer = claude_text_call(claude_apikey, selected_model, messages)

                elif provider == "Ollama本地":
                    messages = list(st.session_state.chat_history)
                    ai_answer = ollama_call(selected_model, messages)

                placeholder.markdown(ai_answer)
                st.session_state.chat_history.append({"role":"assistant", "content": ai_answer})

            except groq.BadRequestError as groq_err:
                err_raw = str(groq_err).lower()
                if "model_decommissioned" in err_raw or "not authorized" in err_raw or "access" in err_raw:
                    ai_answer = "❌你的 Groq 帳號尚未開通此視覺模型權限。\n可以切換供應商為 OpenAI / Claude 繼續使用圖片辨識。"
                else:
                    ai_answer = f"❌Groq請求錯誤：{str(groq_err)}"
                placeholder.error(ai_answer)
                st.session_state.chat_history.append({"role":"assistant", "content": ai_answer})
            except Exception as general_err:
                ai_answer = f"❌執行錯誤：{str(general_err)}"
                placeholder.error(ai_answer)
                st.session_state.chat_history.append({"role":"assistant", "content": ai_answer})
        st.rerun()
