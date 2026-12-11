#pip install -r requirements.txt
# Run with: streamlit run app.py

import streamlit as st
from kiki_step5 import create_chat_history, get_agent_response, add_uploaded_document
from document_tools import ALLOWED_EXTENSIONS, name_looks_like_job, name_looks_like_resume

company_logo = "images/logo.svg"

# Define avatars in one place so every message uses the same ones
AVATARS = {
    "user": "🎓",
    "assistant": "💡",
}

DOC_TYPE_LABELS = {
    "Resume": "resume",
    "Job description": "job_description",
    "Other (transcript, cover letter...)": "other",
}


def display_message(role, content):
    with st.chat_message(role, avatar=AVATARS[role]):
        st.markdown(content)


st.set_page_config(page_title="Kiki - College Career Coach", page_icon=AVATARS["assistant"])
st.image(company_logo)
st.caption("Your college career launch coach")

# Streamlit reruns this script on every interaction,
# so the chat history and upload state must live in session_state.
if "chat_history" not in st.session_state:
    st.session_state.chat_history = create_chat_history()
if "uploaded_names" not in st.session_state:
    st.session_state.uploaded_names = []
if "uploader_key" not in st.session_state:
    st.session_state.uploader_key = 0  # changing the key empties the uploader

# Sidebar
with st.sidebar:
    if st.button("Clear conversation"):
        st.session_state.chat_history = create_chat_history()
        st.rerun()

    with st.expander("My documents", expanded=True):
        st.caption("PDF, DOCX, TXT or MD, up to 10 MB each.")

        # no type is preselected, so a file can never be saved as the wrong type by accident
        doc_type_label = st.radio("What are you uploading?", list(DOC_TYPE_LABELS.keys()), index=None)
        doc_type = DOC_TYPE_LABELS.get(doc_type_label)

        files = st.file_uploader(
            "Choose files",
            type=[ext.lstrip(".") for ext in ALLOWED_EXTENSIONS],
            accept_multiple_files=True,
            key=f"uploader_{st.session_state.uploader_key}",
        )

        # catch the most likely mistakes before anything is saved
        ready = bool(files) and doc_type is not None
        confirmed = True
        if files and doc_type == "resume":
            if len(files) > 1:
                st.warning("Only one resume can be active. Upload one file at a time for a resume.")
                ready = False
            elif name_looks_like_job(files[0].name):
                st.warning(f"'{files[0].name}' looks like a job posting, but you picked Resume. "
                           "Uploading it will replace your current resume.")
                confirmed = st.checkbox("Yes, this really is my resume")
        elif files and doc_type == "job_description":
            if any(name_looks_like_resume(f.name) for f in files):
                st.warning("One of these files looks like a resume. Check that you picked the right type.")
        if files and not doc_type:
            st.info("Pick what you are uploading first.")

        if st.button("Add to Kiki", disabled=not (ready and confirmed)):
            with st.spinner("Reading your files..."):
                for uploaded_file in files:
                    try:
                        message = add_uploaded_document(uploaded_file.name, uploaded_file.getvalue(), doc_type)
                        st.success(message)
                        st.session_state.uploaded_names.append(
                            f"{uploaded_file.name} ({doc_type_label.split(' (')[0].lower()})")
                    except ValueError as e:
                        st.error(str(e))
                    except Exception as e:
                        st.error(f"Something went wrong with '{uploaded_file.name}': {e}")
            st.session_state.uploader_key += 1  # empties the uploader on the next run

        if st.session_state.uploaded_names:
            st.markdown("**Added this session**")
            for name in st.session_state.uploaded_names:
                st.markdown(f"- {name}")

# Show previous messages
for message in st.session_state.chat_history:
    display_message(message["role"], message["content"])

# Handle new input
user_prompt = st.chat_input("Ask Kiki a question...")

if user_prompt:
    display_message("user", user_prompt)

    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        with st.spinner("Kiki is thinking..."):
            try:
                reply = get_agent_response(st.session_state.chat_history, user_prompt)
            except Exception as e:
                # show the error instead of crashing; the history is unchanged, so the student can just ask again
                reply = f"Sorry, something went wrong: {e}"
        st.markdown(reply)
