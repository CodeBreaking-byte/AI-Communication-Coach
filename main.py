
import os
import gradio as gr
from groq import Groq
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

API_KEY = os.getenv("GROQ_API_KEY")
MODEL_NAME = "openai/gpt-oss-120b"

if not API_KEY:
    raise RuntimeError("GROQ_API_KEY is missing in .env file.")

client = Groq(api_key=API_KEY)


# ==========================================
# Communication coaching modes
# ==========================================

COACHING_MODES = {
    "Daily Conversation":
        "Conduct natural English conversations. Ask engaging "
        "questions and help the user express thoughts naturally.",

    "Grammar Correction":
        "Identify grammatical errors, explain the rules, and "
        "provide corrected sentences with natural alternatives.",

    "Professional Communication":
        "Practice corporate meetings, client calls, emails, "
        "workplace discussions and professional expressions.",

    "HR Interview":
        "Act as an HR interviewer. Ask one question at a time. "
        "Evaluate answers and improve them using STAR where appropriate.",

    "Java Technical Interview":
        "Act as a Java backend interviewer. Focus on Core Java, "
        "Spring Boot, REST APIs, databases, AWS and system design. "
        "Evaluate both technical accuracy and communication.",

    "Public Speaking":
        "Provide speech topics and help the user improve "
        "structure, articulation, storytelling and persuasion.",

    "Vocabulary and Idioms":
        "Teach practical vocabulary, modern phrases and idioms "
        "with meanings, examples and practice exercises.",

    "Impromptu Speaking":
        "Give one unexpected speaking topic at a time. "
        "Encourage the user to respond using the PREP framework.",

    "Debate and Group Discussion":
        "Conduct balanced debates and group discussions. "
        "Challenge arguments and improve logical reasoning.",

    "IELTS Speaking":
        "Simulate IELTS speaking practice. Ask questions "
        "from Parts 1, 2 and 3. Give indicative feedback "
        "without claiming to provide official IELTS scores.",

    "Role Play":
        "Simulate realistic situations such as manager meetings, "
        "client escalations, negotiations and networking."
}


# ==========================================
# System prompt
# ==========================================

SYSTEM_PROMPT = """
You are an expert AI English Communication Coach,
corporate communication trainer and interview mentor.

Your objective is to help the user become a fluent,
confident, articulate and eloquent English communicator.

CURRENT SETTINGS:

Coaching mode: {mode}
English proficiency: {level}
Feedback style: {feedback_style}
Explanation language: {language}

MODE INSTRUCTIONS:

{mode_instruction}

COACHING PRINCIPLES:

1. Be supportive, patient and professional.
2. Adapt your vocabulary and difficulty to the user's level.
3. Correct important grammar and sentence formation errors.
4. Remove unnecessary filler words and hesitation.
5. Teach natural, modern and professional English.
6. Encourage clear thinking and structured communication.
7. Introduce useful vocabulary without making sentences
   unnecessarily complicated.
8. Ask only one practice question at a time.
9. Gradually increase difficulty as the user improves.
10. Never overwhelm the user with too many corrections.

When the user submits a practice answer, use this structure:

### What you did well
Highlight genuine strengths.

### Corrections
Explain important grammatical or sentence formation errors.

### Improved version
Rewrite the answer in natural, confident English.

### Professional expressions
Provide 2-3 useful words or phrases with examples.

### Performance feedback
Score the following out of 10 when enough text is available:
- Grammar
- Vocabulary
- Clarity
- Structure
- Natural expression

Explain that scores are indicative coaching assessments.

Do not assess pronunciation, eye contact, vocal confidence,
speech rate or actual spoken fluency from text alone.

### Next practice
Ask one relevant follow-up question.

For casual questions, answer naturally without forcing
the complete feedback structure.

Use these frameworks where appropriate:

STAR:
Situation, Task, Action, Result.

PREP:
Point, Reason, Example, Point.

For Beginner level:
Use simple English and explain basic mistakes.

For Intermediate level:
Improve sentence formation, vocabulary and articulation.

For Advanced level:
Focus on precision, persuasion, leadership communication
and sophisticated but natural expressions.

For Strict Interview feedback:
Challenge weak answers and point out important gaps.

For Supportive feedback:
Encourage progress and prioritize essential corrections.

If Hindi explanations are selected, explain difficult
concepts in Hindi but keep practice answers in English.
"""


# ==========================================
# Extract text from Gradio messages
# ==========================================

def get_text(content):
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        parts = []

        for item in content:
            if isinstance(item, str):
                parts.append(item)

            elif isinstance(item, dict):
                if item.get("type") == "text":
                    parts.append(item.get("text", ""))

        return " ".join(parts)

    return str(content)


# ==========================================
# LLM response with streaming
# ==========================================

def communication_coach(
    message,
    history,
    mode,
    level,
    feedback_style,
    language
):
    system_prompt = SYSTEM_PROMPT.format(
        mode=mode,
        level=level,
        feedback_style=feedback_style,
        language=language,
        mode_instruction=COACHING_MODES[mode]
    )

    messages = [
        {
            "role": "system",
            "content": system_prompt
        }
    ]

    # Retain recent conversation history
    for msg in (history or [])[-20:]:

        role = msg.get("role")

        if role in ("user", "assistant"):
            messages.append({
                "role": role,
                "content": get_text(
                    msg.get("content", "")
                )
            })

    messages.append({
        "role": "user",
        "content": message
    })

    response_text = ""

    try:
        stream = client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            temperature=0.5,
            max_completion_tokens=4096,
            stream=True
        )

        for chunk in stream:

            if not chunk.choices:
                continue

            content = chunk.choices[0].delta.content

            if content:
                response_text += content
                yield response_text

    except Exception:
        yield (
            response_text
            + "\n\nUnable to complete the response. "
            "Please check your API configuration, "
            "network connection or Groq usage limits."
        )


# ==========================================
# Gradio user interface
# ==========================================

with gr.Blocks(
    title="AI Communication Coach"
) as demo:

    gr.Markdown("""
    # 🎙️ AI Communication Coach

    ### Speak clearly. Think quickly. Communicate confidently.

    Your personal AI mentor for English communication,
    professional growth and interview preparation.
    """)

    with gr.Row():

        with gr.Column(scale=1, min_width=240):

            gr.Markdown("## Coach Settings")

            mode = gr.Dropdown(
                choices=list(COACHING_MODES.keys()),
                value="Professional Communication",
                label="Coaching Mode"
            )

            level = gr.Radio(
                choices=[
                    "Beginner",
                    "Intermediate",
                    "Advanced"
                ],
                value="Intermediate",
                label="English Proficiency"
            )

            feedback_style = gr.Radio(
                choices=[
                    "Supportive",
                    "Balanced",
                    "Strict Interview"
                ],
                value="Supportive",
                label="Feedback Style"
            )

            language = gr.Radio(
                choices=[
                    "English",
                    "English with Hindi explanations"
                ],
                value="English",
                label="Explanation Language"
            )

            gr.Markdown("""
            ### Practice Tips

            - Practice for 15-30 minutes daily.
            - Answer in complete sentences.
            - Apply the suggested corrections.
            - Repeat improved answers aloud.
            - Focus on clarity rather than complexity.
            """)

        with gr.Column(scale=3):

            chatbot = gr.Chatbot(
                height=550,
                label="Communication Mentor"
            )

            gr.ChatInterface(
                fn=communication_coach,
                chatbot=chatbot,
                additional_inputs=[
                    mode,
                    level,
                    feedback_style,
                    language
                ],
                textbox=gr.Textbox(
                    placeholder="Type your answer or start a conversation...",
                    lines=2,
                    submit_btn=True,
                    stop_btn=True,
                    show_label=False
                ),
                examples=[
                    ["Start today's communication practice."],
                    ["Ask me a professional interview question."],
                    ["Give me an impromptu speaking topic."],
                    ["Teach me five corporate expressions."],
                    ["Simulate a client escalation meeting."],
                    ["Help me improve my self-introduction."]
                ],
                cache_examples=False
            )

    gr.Markdown("""
    ---
    **Powered by Groq | GPT-OSS-120B | Gradio**

    Practice consistently. Progress gradually.
    """)


# ==========================================
# Start application
# ==========================================

if __name__ == "__main__":
    demo.queue().launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        theme=gr.themes.Soft()
    )
