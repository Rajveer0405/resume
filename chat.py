import os
import mimetypes
from dotenv import load_dotenv
import gradio as gr

from google import genai
from google.genai import types

# --------- ENV + CLIENT SETUP ---------
load_dotenv()
api_key = os.getenv("API_KEY")

if not api_key:
    raise RuntimeError("API_KEY not found in .env file")

# Use default API version (v1). Remove v1alpha.
client = genai.Client(
    api_key=api_key,
    # http_options={"api_version": "v1"},   # optional; can omit
)

MODEL_NAME = "gemini-2.5-flash"   # Updated to a model with better quota limits and performance


# --------- HELPER: GET REAL FILE PATH FROM GRADIO ---------
def get_file_path(file_obj):
    """
    Gradio's File component can return:
    - a string path
    - a dict with 'name' / 'path'
    - a temp file object with .name

    This function normalizes it to a path string.
    """
    if file_obj is None:
        return None

    if isinstance(file_obj, str):
        return file_obj

    # Newer Gradio often gives a dict: {"name": "...", "size": ..., "data": ...}
    if isinstance(file_obj, dict):
        return file_obj.get("name") or file_obj.get("path")

    # Fallback: file-like object with .name
    return getattr(file_obj, "name", None)


# ---------- 1) Resume Scorer & Advisor ----------

def analyze_resume(resume_file, target_role):
    path = get_file_path(resume_file)
    if not path:
        return "⚠️ Please upload your resume as a PDF, DOCX, or image."

    mime_type, _ = mimetypes.guess_type(path)
    if mime_type is None:
        mime_type = "application/pdf"

    try:
        uploaded_file = client.files.upload(
            file=path,
            config=types.UploadFileConfig(mime_type=mime_type),
        )
    except Exception as e:
        return f"❌ File upload failed: {e}"

    prompt_text = f"""
You are an expert resume reviewer, HR professional and ATS optimizer.

Your tasks:
1. Give an **overall resume score out of 100** (justify in 2–3 lines).
2. Briefly summarize the candidate profile (1 short paragraph).
3. List **key strengths** of the resume (bullet points).
4. List **problems / gaps / red flags** (bullet points).
5. Give **very actionable suggestions** to:
   - Improve content (skills, projects, experience, impact, achievements).
   - Improve structure and formatting.
   - Improve wording (strong verbs, metrics, ATS-friendly keywords).
6. End with a short **“Next Steps”** section, telling the candidate what to change first.

Target role (if provided): {target_role or "Not specified"}

Rules:
- Answer in clean **Markdown**.
- Use clear headings and bullet points.
- Be honest but supportive and practical.
"""

    contents = [
        types.Content(
            role="user",
            parts=[
                types.Part(
                    file_data=types.FileData(
                        file_uri=uploaded_file.uri,
                        mime_type=mime_type,
                    )
                )
            ],
        ),
        types.Content(
            role="user",
            parts=[types.Part(text=prompt_text)],
        ),
    ]

    try:
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=contents,
        )
    except Exception as e:
        return f"❌ Model call failed: {e}"

    full_response = ""
    for part in response.candidates[0].content.parts:
        if getattr(part, "text", None):
            full_response += part.text

    return full_response


# ---------- 2) Job Suggestions Based on Resume ----------

def suggest_jobs_from_resume(resume_file, preferred_location, job_level):
    path = get_file_path(resume_file)
    if not path:
        return "⚠️ Please upload your resume as a PDF, DOCX, or image."

    mime_type, _ = mimetypes.guess_type(path)
    if mime_type is None:
        mime_type = "application/pdf"

    try:
        uploaded_file = client.files.upload(
            file=path,
            config=types.UploadFileConfig(mime_type=mime_type),
        )
    except Exception as e:
        return f"❌ File upload failed: {e}"

    prompt_text = f"""
You are a career coach and job recommendation assistant.

Based on this resume, do the following:
1. Infer the candidate's skills, tech stack, domain knowledge and experience level.
2. Suggest **8–12 suitable job roles** for this candidate.
3. For each suggested role, provide:
   - Job title
   - Why this candidate is a good fit (2–3 lines)
   - Example responsibilities (3–5 bullet points)
   - Important skills/keywords to highlight in the resume for that role.
4. Take into account:
   - Preferred location: {preferred_location or "Not specified"}
   - Job level (Fresher / Intern / Junior / Mid / Senior): {job_level or "Not specified"}

Important:
- Do NOT show real-time jobs or company names.
- Just suggest **types of roles** and how to tailor the resume for each.
- Answer in clear **Markdown** with headings and bullet lists.
"""

    contents = [
        types.Content(
            role="user",
            parts=[
                types.Part(
                    file_data=types.FileData(
                        file_uri=uploaded_file.uri,
                        mime_type=mime_type,
                    )
                )
            ],
        ),
        types.Content(
            role="user",
            parts=[types.Part(text=prompt_text)],
        ),
    ]

    try:
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=contents,
        )
    except Exception as e:
        return f"❌ Model call failed: {e}"

    full_response = ""
    for part in response.candidates[0].content.parts:
        if getattr(part, "text", None):
            full_response += part.text

    return full_response


# ---------- 3) Company Side: Shortlist Candidates ----------

def shortlist_resumes(resume_files, job_description):
    if not resume_files:
        return "⚠️ Please upload at least one resume."
    if not job_description or job_description.strip() == "":
        return "⚠️ Please paste the job description."

    contents = []

    jd_prompt = f"""
You are an ATS + senior recruiter.

You will receive:
- One job description.
- Multiple candidate resumes (as separate files).

Your tasks:
1. For EACH candidate, give:
   - A short summary (2–3 lines)
   - Match score out of 100 for this job
   - Key strengths for this job (bullet points)
   - Key gaps / concerns (bullet points)
   - Final recommendation: "Strong Shortlist", "Maybe", or "Reject"
2. At the end, provide a **ranked list** of candidates from best to worst fit.

Return the final answer in **Markdown**.
Refer to candidates as: Candidate 1, Candidate 2, ... in the same order as files are given.
Job Description:
{job_description}
"""

    contents.append(
        types.Content(
            role="user",
            parts=[types.Part(text=jd_prompt)],
        )
    )

    # Upload each resume and attach as separate parts
    for idx, file_obj in enumerate(resume_files, start=1):
        path = get_file_path(file_obj)
        if not path:
            continue

        mime_type, _ = mimetypes.guess_type(path)
        if mime_type is None:
            mime_type = "application/pdf"

        try:
            uploaded_file = client.files.upload(
                file=path,
                config=types.UploadFileConfig(mime_type=mime_type),
            )
        except Exception as e:
            return f"❌ File upload failed for Candidate {idx}: {e}"

        contents.append(
            types.Content(
                role="user",
                parts=[
                    types.Part(text=f"Resume for Candidate {idx}"),
                    types.Part(
                        file_data=types.FileData(
                            file_uri=uploaded_file.uri,
                            mime_type=mime_type,
                        )
                    ),
                ],
            )
        )

    try:
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=contents,
        )
    except Exception as e:
        return f"❌ Model call failed: {e}"

    full_response = ""
    for part in response.candidates[0].content.parts:
        if getattr(part, "text", None):
            full_response += part.text

    return full_response


# ---------- CSS Styling ----------
with open("dark_theme.css", "r") as f:
    custom_css = f.read()

# ---------- Gradio UI ----------

with gr.Blocks(title="AI Resume Toolkit", css=custom_css) as app:
    gr.Markdown(
        """
        # 🧠 AI Resume Toolkit  
        A multi-feature app using Gemini:  
        - 📊 **Resume Scorer & Advisor**  
        - 🔍 **Job Suggestions Based on Your Resume**  
        - 🏢 **Company Shortlisting Assistant (ATS-style)**  
        """
    )

    with gr.Tab("📊 Resume Scorer & Advisor"):
        with gr.Row():
            resume_input_1 = gr.File(
                label="Upload your resume (PDF / DOCX / Image)",
                file_types=[".pdf", ".docx", ".doc", ".png", ".jpg", ".jpeg"],
            )
            target_role_input = gr.Textbox(
                label="Target Job / Role (optional)",
                placeholder="e.g. Python Developer, Data Analyst, ML Engineer",
            )

        analyze_output = gr.Markdown(label="Resume Score & Suggestions")
        analyze_btn = gr.Button("Analyze Resume")

        analyze_btn.click(
            fn=analyze_resume,
            inputs=[resume_input_1, target_role_input],
            outputs=analyze_output,
        )

    with gr.Tab("🔍 Job Suggestions from Resume"):
        with gr.Row():
            resume_input_2 = gr.File(
                label="Upload your resume (PDF / DOCX / Image)",
                file_types=[".pdf", ".docx", ".doc", ".png", ".jpg", ".jpeg"],
            )
            preferred_location = gr.Textbox(
                label="Preferred Location (optional)",
                placeholder="e.g. Indore, Remote, Bangalore",
            )

        job_level = gr.Radio(
            label="Job Level",
            choices=["Fresher", "Intern", "Junior", "Mid", "Senior", "Not Sure"],
            value="Fresher",
        )

        job_output = gr.Markdown(label="Suggested Roles & Guidance")
        job_btn = gr.Button("Suggest Jobs")

        job_btn.click(
            fn=suggest_jobs_from_resume,
            inputs=[resume_input_2, preferred_location, job_level],
            outputs=job_output,
        )

    with gr.Tab("🏢 Company Shortlisting (ATS)"):
        gr.Markdown(
            """
            ### Upload multiple resumes and a Job Description  
            The AI will:
            - Score each candidate for this role  
            - Show strengths & gaps  
            - Recommend Shortlist / Maybe / Reject  
            - Provide a **ranked list**  
            """
        )

        resume_input_multi = gr.File(
            label="Upload candidate resumes (multiple)",
            file_types=[".pdf", ".docx", ".doc", ".png", ".jpg", ".jpeg"],
            file_count="multiple",
        )

        jd_input = gr.Textbox(
            label="Job Description",
            lines=8,
            placeholder="Paste job description here...",
        )

        shortlist_output = gr.Markdown(label="Shortlisting Report")
        shortlist_btn = gr.Button("Run Shortlisting")

        shortlist_btn.click(
            fn=shortlist_resumes,
            inputs=[resume_input_multi, jd_input],
            outputs=shortlist_output,
        )

app.launch(share=True)
