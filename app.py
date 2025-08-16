import os
import tempfile
import gradio as gr

from openai import OpenAI
from langchain_openai import ChatOpenAI
from langchain.agents import create_react_agent, AgentExecutor
from langchain.memory import ConversationBufferMemory
from langchain.prompts import SystemMessagePromptTemplate, PromptTemplate
from langchain import hub
from langchain_core.tools import Tool # Import Tool
from langchain_core.messages import SystemMessage, HumanMessage # Import message types


import docx
from pypdf import PdfReader
import docx2txt
from langdetect import detect

# ---------- Config ----------
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
if not OPENAI_API_KEY:
    raise RuntimeError("Set OPENAI_API_KEY in your environment.")

CHAT_MODEL = "gpt-4o-mini"  # Update to a recommended model
STT_MODEL = "whisper-1"
TTS_MODEL = "tts-1"
TTS_VOICE = "alloy"

client = OpenAI(api_key=OPENAI_API_KEY)

DISCLAIMER = (
    "⚠️ Educational use only. Not a substitute for legal advice. "
    "Consult a licensed advocate for case-specific matters."
)

# ---------- Utility Functions ----------
def extract_text_from_file(file):
    if file is None:
        return ""
    name = file.name.lower()
    if name.endswith(".pdf"):
        reader = PdfReader(file.name)
        return "\n".join([p.extract_text() or "" for p in reader.pages])
    elif name.endswith(".docx"):
        return docx2txt.process(file.name)
    elif name.endswith(".txt"):
        return open(file.name, encoding="utf-8", errors="ignore").read()
    return "[Unsupported file type]"

def transcribe_audio(path):
    with open(path, "rb") as f:
        resp = client.audio.transcriptions.create(model=STT_MODEL, file=f)
    return resp.text

def synthesize_speech(text):
    out_path = tempfile.NamedTemporaryFile(suffix=".mp3", delete=False).name
    with open(out_path, "wb") as f:
        audio = client.audio.speech.create(
            model=TTS_MODEL, voice=TTS_VOICE, input=text
        )
        f.write(audio.read())
    return out_path

def save_doc(text, fmt="docx"):
    if not text.strip():
        return None
    if fmt == "txt":
        out = tempfile.NamedTemporaryFile(suffix=".txt", delete=False).name
        open(out, "w", encoding="utf-8").write(text)
        return out
    out = tempfile.NamedTemporaryFile(suffix=".docx", delete=False).name
    document = docx.Document()
    for line in text.splitlines():
        document.add_paragraph(line)
    document.save(out)
    return out

# Define tools functions (moved before tools list)
def analyze_doc_tool(text: str) -> str:
    """Analyzes uploaded contracts for risks and clarity."""
    return f"Analyze this document:\n{text[:4000]}"

def draft_doc_tool(req: str) -> str:
    """Drafts new contract/complaint templates."""
    return f"Draft a contract/complaint template for: {req}"

def translate_tool(req: str) -> str:
    """Ensures response is in the user’s desired language."""
    lang = detect(req)
    return f"Translate or respond in {lang}. Input: {req}"


# ---------- LangChain Setup ----------
llm = ChatOpenAI(model=CHAT_MODEL, temperature=0.3)

# Define tools (using the defined functions)
tools = [
    Tool(
        name="analyze_document",
        func=analyze_doc_tool,
        description="Analyzes uploaded contracts for risks and clarity."
    ),
    Tool(
        name="draft_document",
        func=draft_doc_tool,
        description="Drafts new contract/complaint templates based on user requirements."
    ),
    Tool(
        name="translate_text",
        func=translate_tool,
        description="Ensures response is in the user’s desired language."
    ),
]


memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)

# Get the prompt for the react agent
prompt = hub.pull("hwchase17/react-chat")

agent = create_react_agent(llm, tools, prompt)

agent_executor = AgentExecutor(agent=agent, tools=tools, memory=memory, verbose=True)

system_prompt = SystemMessage(
    content="You are Legal Ease PK. Provide educational legal information and templates for Pakistan. "
    "Add disclaimers. Use simple, clear formatting. Never claim to replace lawyers."
)

# ---------- Gradio Handler ----------
def handle_chat(history, text, audio, file, task, lang, make_doc, fmt):
    user_input = text or ""
    if audio:
        user_input += "\n(Speech): " + transcribe_audio(audio)
    doc_text = extract_text_from_file(file) if file else ""

    # Build query
    if task == "Analyze Uploaded Document" and doc_text:
        query = f"Please analyze this document:\n{doc_text}"
    elif task == "Draft a New Document":
        query = f"Draft a {fmt} legal template: {user_input}"
    else:
        query = user_input

    if lang != "Auto (match user language)": # Removed extra parenthesis
        query += f"\nRespond in {lang}."

    # Pass only the user's current input to the agent executor
    response = agent_executor.invoke({"input": query})
    response_text = response.get("output", "")


    audio_out = synthesize_speech(response_text) if response_text else None
    doc_out = save_doc(response_text, fmt.lower()) if make_doc else None
    history = (history or []) + [(user_input, response_text)]
    return response_text, audio_out, doc_out, history

# ---------- Gradio UI ----------
with gr.Blocks() as demo:
    gr.Markdown(f"### Legal Ease PK\n{DISCLAIMER}")

    chat_state = gr.State([])

    chatbot = gr.Chatbot(label="Conversation", type='messages') # Updated to type='messages'
    text_in = gr.Textbox(label="Text input")
    audio_in = gr.Audio(sources=["microphone"], type="filepath", label="Voice input")
    file_in = gr.File(label="Upload document", file_types=[".pdf", ".docx", ".txt"])
    task = gr.Radio(
        ["General Q&A", "Analyze Uploaded Document", "Draft a New Document"],
        value="General Q&A",
        label="Task"
    )
    lang = gr.Dropdown(
        ["Auto (match user language)", "Urdu", "English", "Punjabi", "Pashto", "Sindhi", "Balochi", "Saraiki"],
        value="Auto (match user language)",
        label="Output language"
    )
    make_doc = gr.Checkbox(label="Generate downloadable doc", value=False)
    fmt = gr.Radio(["DOCX", "TXT"], value="DOCX", label="Doc format")
    submit = gr.Button("Submit")

    txt_out = gr.Textbox(label="Assistant Reply", lines=12)
    audio_out = gr.Audio(label="Voice Reply")
    download = gr.File(label="Download Document")

    submit.click(
        fn=handle_chat,
        inputs=[chat_state, text_in, audio_in, file_in, task, lang, make_doc, fmt],
        outputs=[txt_out, audio_out, download, chat_state],
    )

if __name__ == "__main__":
    demo.launch()