import streamlit as st
from streamlit_extras.add_vertical_space import add_vertical_space
import os
from dotenv import load_dotenv
from helper import configure_genai, get_gemini_response, extract_pdf_text, prepare_prompt


def init_session_state():
    """Initialize session state variables."""
    if 'processing' not in st.session_state:
        st.session_state.processing = False


def main():
    # Load environment variables
    load_dotenv()
    
    # Initialize session state
    init_session_state()
    
    # Configure Gemini API
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        st.error("🚫 Please set the GOOGLE_API_KEY in your .env file.")
        return

    try:
        configure_genai(api_key)
    except Exception as e:
        st.error(f"⚠️ Failed to configure API: {str(e)}")
        return

    # Sidebar
    with st.sidebar:
        st.title("🎯 Smart ATS")
        st.subheader("About")
        st.write("""
        This Smart ATS helps you:
        - Evaluate how well your resume matches a job description  
        - Identify missing keywords  
        - Get personalized improvement suggestions  
        """)
        add_vertical_space(2)
        st.caption("Built with ❤️ using Gemini 2.5 Flash and Streamlit")

    # Main content
    st.title("📄 Smart ATS Resume Analyzer")
    st.subheader("Optimize Your Resume for ATS Systems")

    jd = st.text_area(
        "Job Description",
        placeholder="Paste the full job description here...",
        help="Enter the complete job description for accurate analysis."
    )

    uploaded_file = st.file_uploader(
        "Upload Your Resume (PDF)",
        type="pdf",
        help="Upload your resume in PDF format."
    )

    # Process button
    if st.button("🔍 Analyze Resume", disabled=st.session_state.processing):
        if not jd:
            st.warning("⚠️ Please enter a job description.")
            return
        if not uploaded_file:
            st.warning("⚠️ Please upload your resume in PDF format.")
            return

        st.session_state.processing = True

        try:
            with st.spinner("📊 Analyzing your resume... please wait..."):
                # Extract resume text
                resume_text = extract_pdf_text(uploaded_file)

                # Prepare structured prompt
                input_prompt = prepare_prompt(resume_text, jd)

                # Get structured response from Gemini 2.5 Flash
                response_json = get_gemini_response(input_prompt)

                # Display results
                st.success("✅ Analysis Complete!")

                # Match percentage
                st.metric("Resume–JD Match Score", response_json.get("JD Match", "N/A"))

                # Missing keywords
                st.subheader("🧩 Missing Keywords")
                missing_keywords = response_json.get("MissingKeywords", [])
                if missing_keywords:
                    st.write(", ".join(missing_keywords))
                else:
                    st.write("🎉 No critical keywords missing!")

                # Profile summary
                st.subheader("🧠 Profile Summary & Suggestions")
                st.write(response_json.get("Profile Summary", "No summary available."))

        except Exception as e:
            st.error(f"❌ An error occurred: {str(e)}")

        finally:
            st.session_state.processing = False


if __name__ == "__main__":
    main()
