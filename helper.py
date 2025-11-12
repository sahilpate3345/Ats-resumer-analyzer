import google.generativeai as genai
import PyPDF2 as pdf
import json
import re


def configure_genai(api_key: str):
    """Configure the Generative AI API with error handling."""
    try:
        genai.configure(api_key=api_key)
    except Exception as e:
        raise Exception(f"❌ Failed to configure Generative AI: {str(e)}")


def get_gemini_response(prompt: str):
    """
    Generate a response using Gemini 2.5 Flash with enhanced error handling,
    JSON extraction, and validation.
    """
    try:
        # ✅ Using latest Gemini 2.5 Flash model
        model = genai.GenerativeModel("gemini-2.5-flash")
        response = model.generate_content(prompt)

        # Check for empty or invalid response
        if not response or not hasattr(response, "text") or not response.text.strip():
            raise Exception("⚠️ Empty or invalid response received from Gemini")

        raw_text = response.text.strip()

        # Try to parse JSON directly
        try:
            response_json = json.loads(raw_text)
        except json.JSONDecodeError:
            # If the response has extra text, extract only the JSON part
            json_pattern = r"\{[\s\S]*\}"
            match = re.search(json_pattern, raw_text)
            if match:
                response_json = json.loads(match.group())
            else:
                raise Exception("❌ Could not extract valid JSON structure from Gemini response")

        # Validate required fields
        required_fields = ["JD Match", "MissingKeywords", "Profile Summary"]
        for field in required_fields:
            if field not in response_json:
                raise ValueError(f"Missing required field in response: {field}")

        # Return validated JSON as dict
        return response_json

    except Exception as e:
        raise Exception(f"⚠️ Error generating Gemini response: {str(e)}")


def extract_pdf_text(uploaded_file):
    """
    Extract text safely from a PDF file using PyPDF2.
    """
    try:
        reader = pdf.PdfReader(uploaded_file)
        if not reader.pages:
            raise Exception("⚠️ PDF file contains no pages")

        text = []
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text.append(page_text)

        combined_text = " ".join(text).strip()
        if not combined_text:
            raise Exception("⚠️ No extractable text found in the PDF")

        return combined_text

    except Exception as e:
        raise Exception(f"❌ Error extracting PDF text: {str(e)}")


def prepare_prompt(resume_text: str, job_description: str):
    """
    Create a structured prompt for Gemini model.
    """
    if not resume_text or not job_description:
        raise ValueError("Resume text and Job Description cannot be empty")

    prompt_template = """
    You are an expert Applicant Tracking System (ATS) evaluator specializing in:
    - Software Engineering
    - Data Science
    - Data Analysis
    - AI and Big Data fields

    Analyze the following resume against the job description and output the result strictly in JSON format.
    The JSON must include the following keys:
    {{
      "JD Match": "percentage between 0-100",
      "MissingKeywords": ["keyword1", "keyword2", ...],
      "Profile Summary": "detailed analysis of match and improvement suggestions"
    }}

    Resume:
    {resume_text}

    Job Description:
    {job_description}

    Ensure your response contains **only valid JSON**, with no extra explanations.
    """

    return prompt_template.format(
        resume_text=resume_text.strip(),
        job_description=job_description.strip()
    )
